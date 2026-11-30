"""Prove the problems of a YAML dataset with the trained model and best-first search.

    python prove.py                                    # all of data/eval-60.yaml
    python prove.py group-sandwich-cancellation -v     # one problem, printing the search
    python prove.py --dataset other.yaml               # another dataset in the same format
    python prove.py --model 300m-sft                   # another model: {220m,300m}-{pretrained,sft,grpo}
    python prove.py --model build/hf/300m-sft          # a local folder, as written by export.py
"""

from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from model import load_model
from problems import Problem, load_dataset
from prompt import load_tokenizer
from repl import LeanRepl, ProofSession, check_proof
from search import best_first_search

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
DEFAULT_DATASET = HERE / "data/eval-60.yaml"
HF_REPO = "lschiemanowski/prover"  # one folder per model: pretrained/, sft/, grpo/
DEFAULT_MATHLIB = WORKSPACE / "lean_data/repos/leanprover-community/mathlib4"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="problems to prove (default: all of them)")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--model", default="220m-grpo", help=f"a folder of {HF_REPO}, or a local folder")
    ap.add_argument("--mathlib", type=Path, default=DEFAULT_MATHLIB)
    ap.add_argument("--expansions", type=int, default=32, help="states to expand per theorem")
    ap.add_argument("--samples", type=int, default=16, help="tactics sampled per expansion")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--time-limit", type=float, default=300.0, help="seconds per theorem")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-v", "--verbose", action="store_true", help="print every state and tactic")
    args = ap.parse_args()

    problems = load_dataset(args.dataset)
    if args.names:
        problems = [p for p in problems if p.name in args.names]
        missing = set(args.names) - {p.name for p in problems}
        if missing:
            ap.error(f"not in {args.dataset.name}: {', '.join(sorted(missing))}")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model)
    if not model_dir.is_dir():  # download it (once; later runs use the local cache)
        model_dir = Path(snapshot_download(HF_REPO, allow_patterns=[f"{args.model}/*"])) / args.model
    if not (model_dir / "config.json").exists():
        ap.error(f"no model {args.model!r}: expected e.g. 220m-grpo, 300m-sft or a local folder")
    model = load_model(model_dir, device)
    tok = load_tokenizer(str(model_dir / "tokenizer.json"))
    # The REPL imports, once at startup, every module any of the problems imports.
    # (For eval-60 that includes all of Mathlib, which takes a while to load.)
    repl = LeanRepl(args.mathlib, tuple(sorted({m for p in problems for m in p.imports})))

    def prove(problem: Problem) -> list[str] | None:
        try:
            session = ProofSession(repl, problem.stmt, problem.preamble)
        except ValueError as e:  # the REPL could not even elaborate the statement
            print(f"  {e}")
            return None
        for tactics in best_first_search(
            model, tok, session, context=problem.context,
            max_expansions=args.expansions, n_samples=args.samples,
            temperature=args.temperature, time_limit=args.time_limit, verbose=args.verbose,
        ):
            ok, message = check_proof(args.mathlib, problem.check_file(tactics))
            if ok:
                return tactics
            print(f"  REPL accepted a proof that the compiler rejected:\n{message}")
        return None

    results = []  # (problem, solved)
    for problem in problems:
        t0 = time.time()
        proof = prove(problem)
        results.append((problem, proof is not None))
        print(f"[{'SOLVED' if proof else 'FAILED'}] {problem.name} ({time.time() - t0:.0f}s)", flush=True)
        if proof:
            print("  " + "\n  ".join(line for tactic in proof for line in tactic.splitlines()))
    repl.close()

    solved = sum(ok for _, ok in results)
    print(f"\nsolved {solved}/{len(results)}")
    by_difficulty = collections.defaultdict(list)
    for problem, ok in results:
        if problem.difficulty:
            by_difficulty[problem.difficulty].append(ok)
    for difficulty, oks in sorted(by_difficulty.items()):
        print(f"  {difficulty}: {sum(oks)}/{len(oks)}")


if __name__ == "__main__":
    main()
