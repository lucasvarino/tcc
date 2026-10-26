"""Modelos compartilhados pelos componentes da plataforma."""

from .track import Track
from .ground_truth import GroundTruth
from .audio import AudioArtifact
from .representation import RepresentationArtifact
from .score import SimilarityScore

__all__ = ["AudioArtifact", "GroundTruth", "RepresentationArtifact", "SimilarityScore", "Track"]
