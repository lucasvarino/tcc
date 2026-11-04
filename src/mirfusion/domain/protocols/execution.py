"""Portas de entrada de áudio e preprocessing da aplicação experimental."""

from typing import Protocol

from mirfusion.domain.models import AudioArtifact, Track, FusionInput


class AudioReader(Protocol):
    def load(self, track: Track) -> AudioArtifact: ...


class AudioProcessor(Protocol):
    def process(self, audio: AudioArtifact) -> AudioArtifact: ...


class ScorePredictor(Protocol):
    def predict_score(self, input: FusionInput) -> float: ...
