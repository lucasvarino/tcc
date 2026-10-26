"""Extração de Chroma CQT desacoplada de matching e fusão."""

from dataclasses import asdict
import hashlib
import json

import librosa
import numpy as np
import scipy

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from mirfusion.preprocessing import CanonicalPreprocessingConfig, CanonicalPreprocessor

from .config import ChromaConfig


class ChromaExtractor:
    """PCM → preprocessing canônico → magnitude CQT → classes de altura.

    Usa CQT full com os defaults da versão fixada de librosa. Não reamostra,
    não aplica HPSS nem aprende parâmetros. Saída: (12, frames), iniciando em C.
    """

    def __init__(
        self,
        config: ChromaConfig | None = None,
        preprocessing_config: CanonicalPreprocessingConfig | None = None,
    ) -> None:
        self.config = config if config is not None else ChromaConfig()
        self.preprocessing_config = (
            preprocessing_config if preprocessing_config is not None else CanonicalPreprocessingConfig()
        )

    @property
    def name(self) -> str:
        return "chroma_cqt"

    @property
    def version(self) -> str:
        return "1.0.0"

    def extract(self, audio: AudioArtifact) -> RepresentationArtifact:
        prepared = CanonicalPreprocessor(self.preprocessing_config).process(audio)
        if prepared.samples.shape[1] != 1:
            raise ValueError("Chroma requer áudio mono; habilite mono no preprocessing canônico.")
        norm = {"max": np.inf, "l1": 1, "l2": 2, None: None}[self.config.norm]
        try:
            values = librosa.feature.chroma_cqt(
                y=prepared.samples[:, 0].astype(np.float64),
                sr=prepared.sample_rate,
                hop_length=self.config.hop_length,
                fmin=self.config.fmin,
                norm=norm,
                threshold=self.config.threshold,
                tuning=self.config.tuning,
                n_chroma=12,
                n_octaves=self.config.n_octaves,
                bins_per_octave=self.config.bins_per_octave,
                window=None,
                cqt_mode="full",
            )
        except librosa.util.exceptions.ParameterError as error:
            raise ValueError(f"Configuração Chroma incompatível com o áudio: {error}") from error
        provenance = {
            "extractor": asdict(self.config),
            "canonical_preprocessing": asdict(self.preprocessing_config),
            "input_sample_rate": audio.sample_rate,
            "input_shape": list(audio.samples.shape),
            "input_pcm_checksum": hashlib.sha256(
                np.asarray(audio.samples, dtype="<f4", order="C").tobytes()
            ).hexdigest(),
            "librosa_version": librosa.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        }
        canonical_json = json.dumps(provenance, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return RepresentationArtifact(
            track_id=audio.track_id,
            representation_name=self.name,
            representation_version=self.version,
            values=values,
            extractor_config_hash=hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
            audio_checksum=audio.checksum,
            metadata={
                "configuration": provenance,
                "implementation": "librosa.feature.chroma_cqt",
                "axes": ["pitch_class", "frame"],
                "pitch_classes": ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"],
                "sample_rate": prepared.sample_rate,
                "hop_seconds": self.config.hop_length / prepared.sample_rate,
                "cqt_mode": "full",
                "spectrum": "cqt_magnitude",
                "chroma_window": None,
                "resampled": False,
                "source_path": str(audio.source_path),
                "references": [
                    "https://librosa.org/doc/0.11.0/generated/librosa.feature.chroma_cqt.html",
                ],
            },
        )
