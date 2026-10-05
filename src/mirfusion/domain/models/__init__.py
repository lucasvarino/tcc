"""Modelos compartilhados pelos componentes da plataforma."""

from .track import Track
from .ground_truth import GroundTruth
from .audio import AudioArtifact

__all__ = ["AudioArtifact", "GroundTruth", "Track"]
