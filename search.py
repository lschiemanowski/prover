"""Best-first proof search: the model proposes tactics, Lean says what happens.

    queue = [initial state]
    repeat:
        take the most promising state from the queue        ("expansion")
        ask the model for k candidate next tactics
        run each one in Lean:
            error      -> drop it
            no goals   -> proof found
            new goals  -> add the new state to the queue

A state's score is the sum of the log-probabilities of the tactics on its path, i.e. the
log-probability the model assigns to the whole proof so far. Best-first search always
expands the highest-scoring state, so it naturally backtracks when a line of attack
keeps failing (every further tactic makes the score lower).
"""

from __future__ import annotations

import heapq
import itertools
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass

from tokenizers import Tokenizer

from model import Transformer, sample
from prompt import build_prompt, decode_tactic, stop_ids
from repl import ProofSession

# Tactics we refuse to run: `native_decide` trusts compiled code (an extra axiom), and the
# `?` tactics run their own (slow) search and only print suggestions.
FORBIDDEN = re.compile(r"\bnative_decide\b|\b(?:exact|apply|rw|simp)\?")


@dataclass
class Node:
    score: float                   # sum of tactic log-probs along the path (higher = better)
    path: tuple[str, ...]          # tactics from the initial state to here
    history: list[tuple[str, str]] # the (state, tactic) pairs along the path, for the prompt
    state: str                     # current goals, as printed by Lean


def propose_tactics(
    model: Transformer, tok: Tokenizer, prompt: str, n: int, temperature: float, max_tokens: int,
) -> list[tuple[str, float]]:
    """Sample n tactics, deduplicate, and return (tactic, log_prob), most likely first."""
    ids = tok.encode(prompt).ids
    ids = ids[-(model.cfg.max_seq_len - max_tokens):]  # too long: drop the oldest tokens
    candidates: dict[str, float] = {}
    for gen_ids, logp in sample(model, ids, n, stop_ids(tok), max_tokens, temperature):
        tactic = decode_tactic(tok, gen_ids)
        if tactic and not FORBIDDEN.search(tactic):
            candidates[tactic] = max(logp, candidates.get(tactic, -float("inf")))
    return sorted(candidates.items(), key=lambda kv: -kv[1])


def best_first_search(
    model: Transformer,
    tok: Tokenizer,
    session: ProofSession,
    context: str,
    max_expansions: int = 64,
    n_samples: int = 16,
    temperature: float = 1.0,
    max_tokens: int = 64,
    time_limit: float = 300.0,
    verbose: bool = False,
) -> Iterator[list[str]]:
    """Yield every tactic list that Lean's REPL accepts as a complete proof.

    It is a generator so the caller can check each proof with the real compiler and
    simply ask for the next one if the check fails.
    """
    start = time.time()
    tiebreak = itertools.count()  # so heapq never has to compare two Nodes
    root = Node(score=0.0, path=(), history=[], state=session.initial_state)
    queue = [(-root.score, next(tiebreak), root)]
    seen_states = {root.state}

    for expansion in range(max_expansions):
        if not queue or time.time() - start > time_limit:
            return
        _, _, node = heapq.heappop(queue)
        prompt = build_prompt(context, session.stmt, node.history, node.state)
        tactics = propose_tactics(model, tok, prompt, n_samples, temperature, max_tokens)
        if verbose:
            print(f"\n[expansion {expansion}] score={node.score:.2f} depth={len(node.path)}")
            print("  " + node.state.replace("\n", "\n  "))

        for tactic, logp in tactics:
            result = session.apply(node.path, tactic)
            if verbose:
                outcome = "error" if not result["ok"] else ("DONE" if result["done"] else "ok")
                print(f"    {logp:7.2f}  {outcome:5}  {tactic!r}")
            if not result["ok"]:
                continue
            child = Node(
                score=node.score + logp,
                path=node.path + (tactic,),
                history=node.history + [(node.state, tactic)],
                state=result["state"],
            )
            if result["done"]:
                yield list(child.path)
            elif child.state not in seen_states:  # reached before by another route: skip
                seen_states.add(child.state)
                heapq.heappush(queue, (-child.score, next(tiebreak), child))
