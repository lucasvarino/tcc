"""Registro dos avaliadores disponíveis."""

from .evaluator import RetrievalEvaluator

EVALUATOR_REGISTRY = {"retrieval": RetrievalEvaluator}
