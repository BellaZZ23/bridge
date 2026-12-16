"""
trabecular.quantum
==================
Pluggable quantum / classical similarity slot.

Interface
---------
Every backend is a :class:`SimilarityBackend` — callable as::

    score = backend(sub_a, sub_b)   # -> float in [-1, 1]

where *sub_a* and *sub_b* are flattened sub-volumes (1-D float arrays).
Subclass ``SimilarityBackend``, implement ``compare``, register in
``SIMILARITY_BACKENDS`` — that is the entire extension protocol.

The slot is experimental and is not used for the results in the BRIDGE paper.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


# ════════════════════════════════════════════════════════════════════════════
# Interface
# ════════════════════════════════════════════════════════════════════════════

class SimilarityBackend(ABC):
    """
    Contract every DVC similarity backend must satisfy.

    Sub-class this and implement :meth:`compare` to create a new backend.
    Register it in :data:`SIMILARITY_BACKENDS` to make it selectable in the
    pipeline UI without touching any upstream code.

    Any backend-specific state (a trained reducer) is held by
    the instance so the upstream DVC loop stays backend-agnostic.
    """

    @abstractmethod
    def compare(self, sub_a: np.ndarray, sub_b: np.ndarray) -> float:
        """
        Compute similarity between two flattened sub-volumes.

        Parameters
        ----------
        sub_a, sub_b : np.ndarray
            1-D float arrays of equal length (reference / deformed patches).

        Returns
        -------
        float
            Similarity score in ``[-1, 1]``.  Higher = more similar.
        """

    def __call__(self, sub_a: np.ndarray, sub_b: np.ndarray) -> float:
        return self.compare(sub_a, sub_b)


# ════════════════════════════════════════════════════════════════════════════
# Classical NCC  (default; numpy only)
# ════════════════════════════════════════════════════════════════════════════

class NCCSimilarity(SimilarityBackend):
    """Normalised cross-correlation. Default classical DVC metric."""

    def compare(self, sub_a: np.ndarray, sub_b: np.ndarray) -> float:
        r = sub_a - sub_a.mean()
        d = sub_b - sub_b.mean()
        denom = np.linalg.norm(r) * np.linalg.norm(d)
        return float(np.dot(r, d) / denom) if denom > 1e-10 else 0.0


def ncc_similarity(ref_patch: np.ndarray, def_patch: np.ndarray) -> float:
    """Functional wrapper around NCCSimilarity (backward compat)."""
    return NCCSimilarity().compare(ref_patch, def_patch)


# ════════════════════════════════════════════════════════════════════════════
# Quantum kernel (optional — companion repo quantum-bone-classification)
# ════════════════════════════════════════════════════════════════════════════

class QuantumKernelSimilarity(SimilarityBackend):
    """
    ZZFeatureMap + QSVM kernel from ``quantum-bone-classification``.

    Optional dependency — requires the companion repo to be installed or
    the ``QKSVM_PATH`` environment variable to point at its root.

    DOI: 10.5281/zenodo.19831152
    """

    def __init__(self, n_components: int = 4, seed: int = 42):
        self.n_components = n_components
        self.seed         = seed
        self._kernel      = None

    def _load(self):
        import os, sys
        from pathlib import Path
        extra = os.environ.get("QKSVM_PATH")
        if extra:
            sys.path.insert(0, extra)
        try:
            from quantum_kernel import ZZKernelSimilarity  # type: ignore
            self._kernel = ZZKernelSimilarity(
                n_components=self.n_components, seed=self.seed)
        except ImportError as exc:
            raise ImportError(
                "QuantumKernelSimilarity requires quantum-bone-classification. "
                "Set QKSVM_PATH or install as a local package. "
                f"Original error: {exc}"
            ) from exc

    def compare(self, sub_a: np.ndarray, sub_b: np.ndarray) -> float:
        if self._kernel is None:
            self._load()
        return self._kernel.compare(sub_a, sub_b)


# ════════════════════════════════════════════════════════════════════════════
# UMAP backend (optional — requires umap-learn)
# ════════════════════════════════════════════════════════════════════════════

def _make_umap_backend():
    try:
        from trabecular.quantum.classical_baseline import UMAPSimilarity
        return UMAPSimilarity(n_components=8, seed=42)
    except Exception:
        return None


# ════════════════════════════════════════════════════════════════════════════
# Registry
# ════════════════════════════════════════════════════════════════════════════

_umap = _make_umap_backend()

SIMILARITY_BACKENDS: dict = {
    "NCC (classical)":                   NCCSimilarity(),
    "Quantum kernel (QKSVM)":            QuantumKernelSimilarity(),
}
if _umap is not None:
    SIMILARITY_BACKENDS["UMAP + NCC (classical baseline)"] = _umap

# UI status — consumed by the pipeline selector
BACKEND_STATUS: dict = {
    "NCC (classical)":                   ("active",   "Default. Numpy only."),
    "Quantum kernel (QKSVM)":            ("optional", "Needs quantum-bone-classification + QKSVM_PATH."),
    "UMAP + NCC (classical baseline)":   ("active" if _umap else "optional",
                                          "pip install umap-learn" if not _umap
                                          else "UMAP available."),
}

__all__ = [
    "SimilarityBackend",
    "NCCSimilarity", "QuantumKernelSimilarity",
    "ncc_similarity",
    "SIMILARITY_BACKENDS", "BACKEND_STATUS",
]
