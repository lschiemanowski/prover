"""Problems, loaded from YAML datasets such as data/eval-60.yaml.

A dataset lists cases, each of which is a whole Lean file:

    cases:
    - name: eval-60/group-sandwich-cancellation
      inputs:
        source: |
          import Mathlib
          namespace FormalizerProblem
          open ...                      <- plus sometimes local defs and instances
          def Target : Prop := ∀ ..., ...
          end FormalizerProblem
      metadata:
        difficulty: easy

We prove `theorem target : <body of Target>` after everything above `def Target`. For the
final check we put `theorem _verified_target : Target := by unfold Target; <proof>` into the
original file, so the proof is checked against exactly the file the dataset contains.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

PROOF_SLOT = "<PROOF>"
TARGET_RE = re.compile(r"(?ms)^def Target : Prop :=\s*(.+?)\s*^end FormalizerProblem\s*\Z")


@dataclass
class Problem:
    name: str
    imports: list[str]   # modules the file imports, e.g. ["Mathlib"]
    stmt: str            # `theorem target : ...` without `:= by`; shown to the model and run in the REPL
    context: str         # text after <|context|>
    preamble: str        # Lean commands elaborated before `stmt` (namespace, opens, local defs)
    check_template: str  # the original file plus a theorem whose proof is PROOF_SLOT
    difficulty: str

    def check_file(self, tactics: list[str]) -> str:
        body = "\n".join("  " + line for tactic in tactics for line in tactic.splitlines())
        return self.check_template.replace(PROOF_SLOT, body)


def parse_case(name: str, source: str, difficulty: str) -> Problem:
    match = TARGET_RE.search(source)
    if not match:
        raise ValueError(f"{name}: expected `def Target : Prop := ...` at the end of the file")
    head = source[: match.start()].strip()  # imports, namespace, opens, local definitions
    import_lines = [line for line in head.splitlines() if line.startswith("import ")]
    preamble = "\n".join(line for line in head.splitlines() if not line.startswith("import ")).strip()
    check_template = (
        source[: match.end(1)]
        + f"\n\ntheorem _verified_target : Target := by\n  unfold Target\n{PROOF_SLOT}\n\n"
        + "end FormalizerProblem\n"
    )
    return Problem(
        name=name.rsplit("/", 1)[-1],
        imports=[line.removeprefix("import ").strip() for line in import_lines],
        stmt=f"theorem target : {match.group(1)}",
        context="\n".join(import_lines) + "\n\n" + preamble,
        preamble=preamble,
        check_template=check_template,
        difficulty=difficulty,
    )


def load_dataset(path: Path) -> list[Problem]:
    cases = yaml.safe_load(path.read_text())["cases"]
    return [
        parse_case(c["name"], c["inputs"]["source"], c.get("metadata", {}).get("difficulty", ""))
        for c in cases
    ]
