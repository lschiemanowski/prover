"""Export the training checkpoints in models/ into folders that can go on Hugging Face.

    python export.py                                # models/*.pt -> build/hf/<name>/
    python export.py --push lschiemanowski/prover   # ... and upload them

Each folder is self-contained:

    <name>/config.json         the model's hyperparameters (model.Config)
    <name>/model.safetensors   the weights in bfloat16
    <name>/tokenizer.json      the tokenizer

safetensors stores plain arrays, so unlike a pickled .pt file, loading it cannot run code.
It cannot store two names for one tensor, so the output head, which is the embedding
matrix again, is left out; model.load_model ties it back.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import safetensors.torch
import torch

HERE = Path(__file__).resolve().parent


def export(ckpt_path: Path, tokenizer_path: Path, out_dir: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    del state["lm_head.weight"]  # tied to tok_emb.weight
    state = {k: v.to(torch.bfloat16).contiguous() for k, v in state.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(state, out_dir / "model.safetensors")
    (out_dir / "config.json").write_text(json.dumps(ckpt["model_cfg"], indent=2) + "\n")
    shutil.copy(tokenizer_path, out_dir / "tokenizer.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=HERE / "models")
    ap.add_argument("--out", type=Path, default=HERE / "build/hf")
    ap.add_argument("--push", metavar="REPO_ID", help="upload to this Hugging Face repo")
    ap.add_argument("--public", action="store_true", help="create the repo as public (default: private)")
    args = ap.parse_args()

    tokenizer = args.models / "tokenizer/tokenizer.json"
    for ckpt in sorted(args.models.glob("*.pt")):
        name = ckpt.stem.removeprefix("lean_").replace("_", "-")  # lean_220m_sft.pt -> 220m-sft
        export(ckpt, tokenizer, args.out / name)
        print(f"{ckpt.name} -> {args.out / name}")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push, private=not args.public, exist_ok=True)
        api.upload_folder(repo_id=args.push, folder_path=args.out, commit_message="Upload models")
        print(f"uploaded to https://huggingface.co/{args.push}")


if __name__ == "__main__":
    main()
