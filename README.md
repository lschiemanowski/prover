# prover

This is a minimal harness for the [`prover` models](https://huggingface.co/lschiemanowski/prover). These are small Transformer based models trained on Lean source code.

The model is given a theorem to prove. At every step it is shown the current proof state and is asked to generate a tactic. Here is what a transcript looks like
```
<|context|>
import Mathlib

namespace FormalizerProblem
<|target_stmt|>
theorem target : ∀ (G : Type*) [Group G] (a b c : G),
    a * b * c = a → b * c = 1
<|proof|>
<|state|>
⊢ ∀ (G : Type u_1) [inst : Group G] (a b c : G), a * b * c = a → b * c = 1
<|tactic|>
intro G _ a b c h
<|state|>
G : Type u_1
inst✝ : Group G
a b c : G
h : a * b * c = a
⊢ b * c = 1
<|tactic|>
```
The proof state is where the harness invokes Lean.

The harness comes with a set of problems, `data/eval-60.yaml`.

## Usage

You need Lean (via [elan](https://github.com/leanprover/elan)) and a built Mathlib checkout. Then run

```bash
uv run prove.py --model 220m-grpo --mathlib path/to/mathlib4
```

This proves every problem in `data/eval-60.yaml` and prints the proofs it finds and the number solved.

- `--model` is a model size and training stage, `220m` or `300m` and `pretrained`, `sft` or `grpo` (e.g. `300m-sft`), downloaded from Hugging Face on first use. It can also be a local model folder.
- `--dataset other.yaml` uses another dataset in the same format.
- Name problems to prove only those, and add `-v` to print every state and tactic the search tries: `uv run prove.py group-sandwich-cancellation -v`.

The first run compiles the Lean REPL, which takes about a minute.

## Results

Problems solved out of the 60 in `eval-60`, each proof checked by compiling it with Lean:

| model | solved |
|---|---|
| [`220m-pretrained`](https://huggingface.co/lschiemanowski/prover/tree/main/220m-pretrained) | 35/60 |
| [`220m-sft`](https://huggingface.co/lschiemanowski/prover/tree/main/220m-sft) | 35/60 |
| [`220m-grpo`](https://huggingface.co/lschiemanowski/prover/tree/main/220m-grpo) | 43/60 |
| [`300m-pretrained`](https://huggingface.co/lschiemanowski/prover/tree/main/300m-pretrained) | 37/60 |
| [`300m-sft`](https://huggingface.co/lschiemanowski/prover/tree/main/300m-sft) | 39/60 |
| [`300m-grpo`](https://huggingface.co/lschiemanowski/prover/tree/main/300m-grpo) | 43/60 |

For comparison, in the [formalizer](https://github.com/lschiemanowski/formalizer) harness on the same problems, Qwen 3.5 9B solves 46/60 and Gemma 4 12B solves 15/60.




