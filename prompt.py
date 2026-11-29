"""The prompt format the model was trained on, and how to read a tactic back out.

There is no chat template. The model was trained on plain documents like:

    <|file|> repo/path/File.lean
    <|context|>
    import Mathlib.Tactic
    ...nearby definitions / candidate lemmas...
    <|target_stmt|>
    theorem foo (a b : ℕ) : a + b = b + a
    <|proof|>
    <|state|>
    a b : ℕ
    ⊢ a + b = b + a
    <|tactic|>
    rw [Nat.add_comm]
    <|state|>
    no goals
    <|premises|>
    Nat.add_comm
    <|endoftext|>

Post-training only put loss on the text after each <|tactic|>, up to and including the
next <|state|> token. So if we stop the document right after "<|tactic|>\\n", the model
writes one tactic and then emits <|state|> to say "done". The proof states themselves
always come from Lean, never from the model.
"""

from __future__ import annotations

from tokenizers import Tokenizer

CONTEXT = "<|context|>"
TARGET_STMT = "<|target_stmt|>"
PROOF = "<|proof|>"
STATE = "<|state|>"
TACTIC = "<|tactic|>"
PREMISES = "<|premises|>"
EOS = "<|endoftext|>"

# Any of these after a tactic means the model has finished writing it.
STOP_TOKENS = (STATE, TACTIC, PREMISES, EOS)

# Like the original harness, only show the most recent steps so long proofs fit the window.
MAX_HISTORY = 8


def build_prompt(context: str, stmt: str, history: list[tuple[str, str]], state: str) -> str:
    """history: earlier (state, tactic) pairs on this proof path. state: the current goal(s)."""
    parts = [f"{CONTEXT}\n{context}", f"{TARGET_STMT}\n{stmt}", PROOF]
    for past_state, past_tactic in history[-MAX_HISTORY:]:
        parts += [f"{STATE}\n{past_state}", f"{TACTIC}\n{past_tactic}"]
    parts += [f"{STATE}\n{state}", f"{TACTIC}\n"]
    return "\n".join(parts)


def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def stop_ids(tok: Tokenizer) -> set[int]:
    return {tok.token_to_id(t) for t in STOP_TOKENS}


def decode_tactic(tok: Tokenizer, ids: list[int]) -> str:
    """Generated ids (stop token already removed) -> tactic text, e.g. 'simp [h]'."""
    return tok.decode(ids, skip_special_tokens=False).strip()
