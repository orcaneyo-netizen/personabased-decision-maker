"""
A tiny dependency-free local LLM fallback.
Implements a simple word-level Bigram language model that can
be trained on persona descriptions and generate short suggestions.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Dict, List, Tuple


def _tokenize(text: str) -> List[str]:
    # Basic tokenization: split on non-word characters, keep words
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9']+", text)]
    return tokens if tokens else ["<empty>"]


class SmallLLM:
    def __init__(self, seed: int | None = 42):
        self.bigram_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.unigram_counts: Dict[str, int] = defaultdict(int)
        self.vocab: set[str] = set()
        self.random = random.Random(seed)
        self.trained = False

    def train(self, texts: List[str]) -> None:
        for text in texts:
            tokens = _tokenize(text)
            for tok in tokens:
                self.unigram_counts[tok] += 1
            self.vocab.update(tokens)
            # add sentence start/end markers for a bit more coherence
            tokens = ["<s>"] + tokens + ["</s>"]
            for a, b in zip(tokens, tokens[1:]):
                self.bigram_counts[(a, b)] += 1
        self.trained = True

    def _next_token(self, prev: str) -> str:
        # collect candidates
        candidates = [(b, c) for (a, b), c in self.bigram_counts.items() if a == prev]
        if not candidates:
            # backoff: sample from unigram distribution
            total = sum(self.unigram_counts.values()) or 1
            r = self.random.uniform(0, total)
            acc = 0.0
            for tok, cnt in self.unigram_counts.items():
                acc += cnt
                if acc >= r:
                    return tok
            return self.random.choice(list(self.vocab)) if self.vocab else "ok"
        # weighted sample by bigram counts
        total = sum(c for _, c in candidates)
        r = self.random.uniform(0, total)
        acc = 0.0
        for tok, cnt in candidates:
            acc += cnt
            if acc >= r:
                return tok
        return candidates[-1][0]

    def generate(self, prompt: str, max_tokens: int = 50) -> str:
        if not self.trained:
            return "Local LLM not trained."
        tokens = _tokenize(prompt)
        prev = tokens[-1] if tokens else "<s>"
        out: List[str] = []
        for _ in range(max_tokens):
            nxt = self._next_token(prev)
            if nxt == "</s>":
                break
            if nxt == "<s>":
                # avoid restarting
                nxt = self._next_token(prev)
                if nxt == "</s>":
                    break
            out.append(nxt)
            prev = nxt
        # simple post-process: capitalize first char
        text = " ".join(out).strip()
        return text[:1].upper() + text[1:] if text else ""


def build_small_llm_from_personas(persona_objects: List[dict]) -> SmallLLM:
    """
    Build and train a SmallLLM instance from persona descriptions.
    Expects persona dicts with a 'name' and 'description' field.
    """
    llm = SmallLLM(seed=123)
    corpus: List[str] = []
    for p in persona_objects or []:
        desc = None
        if isinstance(p, dict):
            desc = p.get("description") or p.get("summary") or p.get("name")
        else:
            # handle object-like personas
            desc = getattr(p, "description", None) or getattr(p, "summary", None) or getattr(p, "name", None)
        if isinstance(desc, str) and desc.strip():
            corpus.append(desc)
    if not corpus:
        corpus = [
            "Generalist: pragmatic, balanced decision-making, risk-aware and outcome-focused.",
            "Innovator: creative, rapid prototyping, iterative learning, bold bets with guardrails.",
            "Operator: execution excellence, process discipline, alignment and accountability."
        ]
    llm.train(corpus)
    return llm