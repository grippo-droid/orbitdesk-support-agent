"""Local model backends.

Two backends are provided behind the same small interface:

- "hf"   : real local Hugging Face models (sentence-transformers for
           embeddings, transformers for generation). This is the backend
           required by the assignment and the one used for the submitted
           video / sample outputs.
- "stub" : a deterministic, dependency-light backend (TF-IDF + a template
           answer builder) used only for fast unit tests and for exercising
           the graph in network-restricted environments. It is never used to
           produce the graded sample outputs — see outputs/README.md.

Swapping backends only changes *how* embed()/generate() are computed; the
graph, routing and verification logic are identical either way, which is the
"clear separation between deterministic code and model reasoning" the
assignment asks for.
"""

from __future__ import annotations

import time
from typing import List, Protocol

import numpy as np

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL_NAME = "google/flan-t5-small"

# Floor on generated length. flan-t5-small, asked a closed question against
# retrieved evidence, will happily emit a 1-2 token answer ("No", or even just
# the bracketed citation "[KB-005]"). Such answers carry no verifiable content
# - the groundedness check has nothing to measure and correctly rejects them,
# which sends an otherwise answerable question down the safe_failure path. A
# small floor forces the model to actually state the explanation. Measured
# against all five sample questions, 16 leaves the generated text unchanged
# where the model was already answering properly, and only bites on the
# degenerate collapse; 24+ starts padding answers with copied evidence and
# costs up to 9x latency. See README "Verification thresholds".
MIN_NEW_TOKENS = 16


def _resolved_revision(obj) -> str:
    """Best-effort exact commit hash the weights were loaded from.

    Works offline (reads the hash transformers stamped onto the config when it
    resolved the snapshot); returns "unresolved" rather than raising if a
    future version stops recording it.
    """
    return getattr(getattr(obj, "config", None), "_commit_hash", None) or "unresolved"


class Embedder(Protocol):
    def encode(self, texts: List[str]) -> np.ndarray: ...


class Generator(Protocol):
    def generate(self, prompt: str, max_new_tokens: int = 220) -> str: ...


# ---------------------------------------------------------------------------
# Real local Hugging Face backends
# ---------------------------------------------------------------------------


class HFEmbedder:
    """Wraps sentence-transformers/all-MiniLM-L6-v2 for local embeddings."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        start = time.perf_counter()
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        # Record the exact resolved revision hash for the assignment report.
        # SentenceTransformer wraps an AutoModel in its first module, whose
        # config carries the commit hash the weights were resolved from.
        self.revision = _resolved_revision(getattr(self.model[0], "auto_model", None))
        self.load_time_s = time.perf_counter() - start

    def encode(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )


class HFGenerator:
    """Wraps a small local seq2seq Hugging Face LM (flan-t5-small by default).

    flan-t5-small is intentionally chosen for this assignment: it is
    ~80M parameters (roughly 300MB), runs comfortably on CPU with sub-second
    to low-second latency, and instruction-tuned models of this family are
    reliable at constrained "answer only from the given context" prompting,
    which matters more here than fluency. See README.md "Model choices" for
    the trade-off discussion (a causal chat model such as
    Qwen2.5-0.5B-Instruct is noted there as a fluent-but-heavier alternative).
    """

    def __init__(
        self,
        model_name: str = GENERATION_MODEL_NAME,
        device: str = "cpu",
    ):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        start = time.perf_counter()
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(device)
        # Record the exact resolved revision hash for the assignment report.
        self.revision = _resolved_revision(self.model)
        self.load_time_s = time.perf_counter() - start

    def generate(self, prompt: str, max_new_tokens: int = 220) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=MIN_NEW_TOKENS,
            num_beams=4,
            no_repeat_ngram_size=3,
        )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Deterministic stub backends (tests / offline sandbox demonstration only)
# ---------------------------------------------------------------------------


class StubEmbedder:
    """TF-IDF based embedder. No network, no torch. Used for unit tests and
    for the sandbox demo run in this repository (see outputs/README.md)."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.model_name = "stub-tfidf"
        self.revision = "n/a"
        self.device = "cpu"
        self._vectorizer = TfidfVectorizer()
        self._fitted = False
        self.load_time_s = 0.0

    def fit(self, corpus: List[str]):
        self._vectorizer.fit(corpus)
        self._fitted = True

    def encode(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        mat = self._vectorizer.transform(texts).toarray()
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


class StubGenerator:
    """Deterministic extractive template generator. Concatenates the top
    retrieved passages into a grounded answer without any model call. Used so
    the graph, routing and verification logic can be exercised and unit
    tested without downloading gigabytes of model weights."""

    def __init__(self):
        self.model_name = "stub-extractive"
        self.revision = "n/a"
        self.load_time_s = 0.0

    def generate(self, prompt: str, max_new_tokens: int = 220) -> str:
        # The prompt already contains "Evidence:\n<passages>\n\nQuestion: ..."
        # Extract the evidence block and return a lightly templated answer so
        # the same verification checks (groundedness, source presence) apply.
        marker = "Evidence:"
        if marker in prompt:
            evidence = prompt.split(marker, 1)[1].split("Question:")[0].strip()
        else:
            evidence = ""
        sentences = [s.strip() for s in evidence.split("\n") if s.strip()]
        top = sentences[:4]
        if not top:
            return "I don't have enough supported information to answer this."
        return "Based on the current documentation: " + " ".join(top)


class InducedFailureStubGenerator(StubGenerator):
    """A StubGenerator that deliberately returns an ungrounded first answer.

    Used only in scripts/demo_verification_retry.py to deterministically
    exercise the verify -> revise -> verify retry loop for the required
    "initial generated answer fails verification" test case, without relying
    on an LLM happening to hallucinate on a given run. It behaves exactly
    like StubGenerator once feedback text (added by graph.revise_node) is
    present in the prompt, i.e. from the second attempt onward.
    """

    def generate(self, prompt: str, max_new_tokens: int = 220) -> str:
        if "previous attempt failed verification" in prompt:
            return super().generate(prompt)
        return "This is generally a known issue and should resolve itself soon."


class AlwaysFailStubGenerator(StubGenerator):
    """Never produces a groundable answer. Used in tests to exercise the
    safe_failure path (verification still fails after the revision budget)."""

    def generate(self, prompt: str, max_new_tokens: int = 220) -> str:
        return "This is generally a known issue and should resolve itself soon."


def build_embedder(backend: str) -> Embedder:
    if backend == "hf":
        return HFEmbedder()
    if backend == "stub":
        return StubEmbedder()
    raise ValueError(f"Unknown backend: {backend}")


def build_generator(backend: str) -> Generator:
    if backend == "hf":
        return HFGenerator()
    if backend == "stub":
        return StubGenerator()
    raise ValueError(f"Unknown backend: {backend}")
