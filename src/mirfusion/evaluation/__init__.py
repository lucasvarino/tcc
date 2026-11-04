"""Métricas e avaliação de retrieval sem dependência de áudio ou storage."""

from .evaluator import RetrievalEvaluator
from .metrics import retrieval_metrics

__all__ = ["RetrievalEvaluator", "retrieval_metrics"]
