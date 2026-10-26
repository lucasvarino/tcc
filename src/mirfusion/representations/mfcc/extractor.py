"""Extração de MFCC manual com proveniência reprodutível."""

from dataclasses import asdict
import hashlib
import json

import numpy as np

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from mirfusion.preprocessing import CanonicalPreprocessingConfig, CanonicalPreprocessor

from .config import MFCCConfig
from .spectral import _compute_mfcc, _mel_filterbank


class MFCCExtractor:
    """PCM → mono canônico → janela → potência → Mel → dB → DCT-II.

    Não reamostra nem normaliza amplitude por padrão. Toda aritmética de
    extração usa float64; a saída é (n_mfcc, frames). Nenhum estado é aprendido.
    As opções de preprocessing canônico são compostas, não reimplementadas.
    """

    def __init__(
        self,
        config: MFCCConfig | None = None,
        preprocessing_config: CanonicalPreprocessingConfig | None = None,
    ) -> None:
        self.config = config if config is not None else MFCCConfig()
        self.preprocessing_config = (
            preprocessing_config if preprocessing_config is not None else CanonicalPreprocessingConfig()
        )

    @property
    def name(self) -> str:
        return "mfcc"

    @property
    def version(self) -> str:
        return "1.0.0"

    def extract(self, audio: AudioArtifact) -> RepresentationArtifact:
        # Valida o banco antes de processar o sinal completo.
        filters = _mel_filterbank(self.config, audio.sample_rate)
        prepared = CanonicalPreprocessor(self.preprocessing_config).process(audio)
        if prepared.samples.shape[1] != 1:
            raise ValueError("MFCC requer áudio mono; habilite mono no preprocessing canônico.")
        values = _compute_mfcc(prepared.samples[:, 0].astype(np.float64), self.config, filters)
        # Além das opções conhecidas, identifica transformações anteriores do PCM:
        # AudioArtifact.checksum identifica apenas o arquivo original.
        input_pcm_checksum = hashlib.sha256(
            np.asarray(audio.samples, dtype="<f4", order="C").tobytes()
        ).hexdigest()
        provenance = {
            "extractor": asdict(self.config),
            "canonical_preprocessing": asdict(self.preprocessing_config),
            "input_sample_rate": audio.sample_rate,
            "input_shape": list(audio.samples.shape),
            "input_pcm_checksum": input_pcm_checksum,
            "numpy_version": np.__version__,
        }
        canonical_json = json.dumps(provenance, sort_keys=True, separators=(",", ":"), allow_nan=False)
        config_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        return RepresentationArtifact(
            track_id=audio.track_id,
            representation_name=self.name,
            representation_version=self.version,
            values=values,
            extractor_config_hash=config_hash,
            audio_checksum=audio.checksum,
            metadata={
                "configuration": provenance,
                "implementation": "manual_numpy",
                "reference_implementation": "librosa 0.11.0 (float64 mel basis)",
                "axes": ["coefficient", "frame"],
                "sample_rate": prepared.sample_rate,
                "win_length": self.config.win_length or self.config.n_fft,
                "window_seconds": (self.config.win_length or self.config.n_fft) / prepared.sample_rate,
                "hop_seconds": self.config.hop_length / prepared.sample_rate,
                "fmax": self.config.fmax if self.config.fmax is not None else prepared.sample_rate / 2.0,
                "frame_time_offset_samples": 0 if self.config.center else self.config.n_fft // 2,
                "pad_mode": "constant",
                "spectrum": "unnormalized_rfft_magnitude_squared",
                "log": "10_log10_ref_1",
                "dct_type": 2,
                "dct_norm": "ortho",
                "includes_c0": True,
                "preemphasis": 0.0,
                "lifter": 0,
                "resampled": False,
                "source_path": str(audio.source_path),
                "references": [
                    "https://doi.org/10.1109/TASSP.1980.1163420",
                    "https://librosa.org/doc/0.11.0/_modules/librosa/feature/spectral.html",
                    "https://librosa.org/doc/0.11.0/_modules/librosa/filters.html",
                ],
            },
        )
