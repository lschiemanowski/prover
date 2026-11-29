"""Talking to Lean: the tactic REPL (to explore proofs) and the plain compiler (to check them).

The REPL lives in repl/TacticRepl.lean. It is compiled once into a native binary and run
inside the Mathlib checkout (via `lake env`) so that `import Mathlib.Tactic` resolves to
the prebuilt .olean files.
"""

from __future__ import annotations

import hashlib
import json
import re
import select
import subprocess
import tempfile
from pathlib import Path

REPL_SOURCE = Path(__file__).parent / "repl" / "TacticRepl.lean"
BUILD_DIR = Path(__file__).parent / "build"


def build_repl(mathlib_root: Path) -> Path:
    """Compile TacticRepl.lean (Lean -> C -> native binary). Cached by source + toolchain."""
    toolchain = (mathlib_root / "lean-toolchain").read_text().strip()
    digest = hashlib.sha256(toolchain.encode() + REPL_SOURCE.read_bytes()).hexdigest()[:12]
    binary = (BUILD_DIR / f"tactic_repl_{digest}").resolve()
    if binary.exists():
        return binary
    BUILD_DIR.mkdir(exist_ok=True)
    c_file = binary.with_suffix(".c")
    print(f"compiling {REPL_SOURCE.name} for {toolchain} ...", flush=True)
    lake_env = ["lake", "env"]
    subprocess.run(
        [*lake_env, "lean", f"--root={REPL_SOURCE.parent}", "-c", str(c_file), str(REPL_SOURCE)],
        cwd=mathlib_root, check=True,
    )
    subprocess.run(
        [*lake_env, "leanc", "-O2", str(c_file), "-o", str(binary), "-lleanshared"],
        cwd=mathlib_root, check=True,
    )
    return binary


class LeanRepl:
    """A long-running REPL process. Proof states are referred to by integer ids ("sid")."""

    def __init__(self, mathlib_root: Path, modules: tuple[str, ...] = ("Mathlib.Tactic",)) -> None:
        self.cmd = ["lake", "env", str(build_repl(mathlib_root)), *modules]
        self.cwd = mathlib_root
        self.restarts = 0  # bumped whenever the process is replaced (all sids become invalid)
        self._launch()

    def _launch(self) -> None:
        # Lean writes warnings and the occasional internal panic message to stderr; keep
        # them out of the terminal but around for debugging.
        stderr_log = open(BUILD_DIR / "repl-stderr.log", "a")
        self.proc = subprocess.Popen(
            self.cmd, cwd=self.cwd, text=True, bufsize=1,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_log,
        )
        banner = self.proc.stdout.readline()  # importing Mathlib takes a few seconds
        if json.loads(banner or "{}").get("ready") is not True:
            raise RuntimeError(f"REPL failed to start; see {stderr_log.name}")

    def _restart(self) -> None:
        self.proc.kill()
        self.proc.wait()
        self.restarts += 1
        self._launch()

    def request(self, payload: dict, timeout: float) -> dict:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
        line = self.proc.stdout.readline() if ready else ""
        if not line:  # timed out (e.g. a looping `simp`) or crashed
            self._restart()
            return {"ok": False, "error": "timeout or crash; REPL restarted"}
        return json.loads(line)

    def start(self, stmt: str, preamble: str = "") -> dict:
        """Elaborate `stmt := by sorry` and return the initial proof state."""
        self.request({"cmd": "reset"}, timeout=10)  # drop states from the previous theorem
        return self.request({"cmd": "start", "stmt": stmt, "preamble": preamble}, timeout=60)

    def step(self, sid: int, tactic: str, timeout: float = 10) -> dict:
        """Run one tactic on state `sid`. Returns {"ok", "sid", "state", "done"} or {"ok": False, "error"}."""
        return self.request({"cmd": "step", "sid": sid, "tactic": tactic}, timeout=timeout)

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()


class ProofSession:
    """One theorem in the REPL, with proof states named by the tactics that led to them.

    The search refers to a state by its path, a tuple of tactics from the start. We remember
    which REPL sid each path got. If the REPL had to be restarted (all sids lost), we
    rebuild a state by replaying its path.
    """

    def __init__(self, repl: LeanRepl, stmt: str, preamble: str = "") -> None:
        self.repl, self.stmt, self.preamble = repl, stmt, preamble
        self.sids: dict[tuple[str, ...], int] = {}
        self.seen_restarts = repl.restarts
        first = repl.start(stmt, preamble)
        if not first["ok"]:
            raise ValueError(f"Lean rejected the statement: {first['error']}")
        self.sids[()] = first["sid"]
        self.initial_state = first["state"]

    def apply(self, path: tuple[str, ...], tactic: str) -> dict:
        """Run `tactic` in the state reached by `path`."""
        result = self.repl.step(self._sid(path), tactic)
        if result["ok"]:
            self.sids[path + (tactic,)] = result["sid"]
        return result

    def _sid(self, path: tuple[str, ...]) -> int:
        if self.repl.restarts != self.seen_restarts:  # REPL restarted: forget all sids
            self.sids.clear()
            self.seen_restarts = self.repl.restarts
        if path not in self.sids:
            if path:
                result = self.repl.step(self._sid(path[:-1]), path[-1])
            else:
                result = self.repl.start(self.stmt, self.preamble)
            if not result["ok"]:
                raise RuntimeError(f"replaying {path} failed: {result['error']}")
            self.sids[path] = result["sid"]
        return self.sids[path]


def check_proof(mathlib_root: Path, lean_source: str, timeout: float = 300) -> tuple[bool, str]:
    """Compile a complete .lean file with the real Lean compiler. This is the ground truth:
    the REPL is only used to explore, and checks each tactic only in isolation."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Proof.lean"
        path.write_text(lean_source)
        try:
            res = subprocess.run(
                ["lake", "env", "lean", str(path)],
                cwd=mathlib_root, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    output = (res.stdout + res.stderr).strip()
    # `sorry` is only a warning, so the exit code alone does not catch it. (Older Lean versions
    # quote it as 'sorry', newer ones as `sorry`.)
    uses_sorry = re.search(r"declaration uses ['`]sorry['`]", output) is not None
    return res.returncode == 0 and not uses_sorry, output
