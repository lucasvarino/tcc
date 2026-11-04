"""Modelos compartilhados pelos componentes da plataforma."""

from .experiment import ExperimentResult
from .cross_list import CrossListProtocol
from .fusion import FusionInput
from .ranking import QueryRanking
from .evaluation import EvaluationReport, MetricSummary, QueryEvaluation
from .track import Track
from .ground_truth import GroundTruth
from .audio import AudioArtifact
from .representation import RepresentationArtifact
from .score import SimilarityScore
from .retrieval import RetrievalFold, RetrievalPartition
from .score_table import ScoreRecord, ScoreTable

__all__ = ["ExperimentResult",
    "FusionInput",
    "CrossListProtocol", "QueryRanking", "EvaluationReport", "MetricSummary", "QueryEvaluation",
    "AudioArtifact", "GroundTruth", "RepresentationArtifact", "SimilarityScore", "Track",
    "RetrievalFold", "RetrievalPartition", "ScoreRecord", "ScoreTable",
]
