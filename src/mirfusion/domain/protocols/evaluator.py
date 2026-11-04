"""Contrato de avaliação de rankings prontos."""

from collections.abc import Sequence
from typing import Protocol

from mirfusion.domain.models.evaluation import EvaluationReport
from mirfusion.domain.models.ranking import QueryRanking


class Evaluator(Protocol):
    def evaluate(self, rankings: Sequence[QueryRanking]) -> EvaluationReport: ...
