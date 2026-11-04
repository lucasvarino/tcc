"""Chroma CQT em blocos temporais, sem comparação ou fusão de scores."""

from dataclasses import asdict
import hashlib
import json

import librosa
import numpy as np
import scipy

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from mirfusion.preprocessing import CanonicalPreprocessor
from mirfusion.representations.chroma import ChromaExtractor
from .config import BeatChromaConfig


def interval_means(chroma: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    """Média temporal exata de frames constantes por partes, incluindo frações.

    Entrada (pitch, frame); saída (intervalo, pitch), sem frames descartados
    entre as primeiras e últimas fronteiras de batida.
    """
    boundaries = np.asarray(boundaries, dtype=np.float64)
    if (chroma.ndim != 2 or chroma.shape[0] != 12 or not np.isfinite(chroma).all()
            or boundaries.ndim != 1 or len(boundaries) < 2 or not np.isfinite(boundaries).all()
            or np.any(np.diff(boundaries) <= 0) or boundaries[0] < 0 or boundaries[-1] > chroma.shape[1]):
        raise ValueError("Chroma ou fronteiras de intervalos inválidos.")
    prefix = np.pad(np.cumsum(chroma, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    index = np.floor(boundaries).astype(int)
    fraction = boundaries - index
    integral = prefix[:, index] + chroma[:, np.minimum(index, chroma.shape[1] - 1)] * fraction
    return (np.diff(integral, axis=1) / np.diff(boundaries)).T


def stack_beats(frames: np.ndarray, beats_per_block: int, frames_per_beat: int) -> np.ndarray:
    length = beats_per_block * frames_per_beat
    if (frames.ndim != 2 or frames.shape[1] != 12 or len(frames) < length
            or len(frames) % frames_per_beat):
        raise ValueError("Frames de Chroma insuficientes ou incompatíveis com as batidas.")
    return np.stack([frames[start:start + length].reshape(-1)
                     for start in range(0, len(frames) - length + 1, frames_per_beat)]).astype(np.float32)


class BeatChromaExtractor:
    def __init__(self, config: BeatChromaConfig | None = None) -> None:
        self.config = config if config is not None else BeatChromaConfig()

    @property
    def name(self) -> str:
        return "beat_chroma_cqt"

    @property
    def version(self) -> str:
        return "1.0.0"

    def extract(self, audio: AudioArtifact) -> RepresentationArtifact:
        prepared = CanonicalPreprocessor().process(audio)
        raw = ChromaExtractor(self.config.chroma).extract(prepared)
        global_chroma = raw.values.mean(axis=1)
        if not np.any(global_chroma):
            raise ValueError("Chroma silencioso não contém informação tonal.")
        onset = librosa.onset.onset_strength(y=prepared.samples[:, 0].astype(np.float64), sr=prepared.sample_rate,
                                             hop_length=self.config.chroma.hop_length)
        ranges, arrays, seen = [], [], {}
        offset = 0
        for bias in self.config.tempo_biases:
            _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=prepared.sample_rate,
                                               hop_length=self.config.chroma.hop_length, start_bpm=bias,
                                               tightness=self.config.beat_tightness, trim=True)
            if len(beats) <= self.config.beats_per_block:
                raise ValueError(f"Batidas insuficientes para bias={bias}: {len(beats)}.")
            key = tuple(beats.tolist())
            if key in seen:
                original = ranges[seen[key]]
                ranges.append({**original, "tempo_bias": bias, "duplicate_of_bias": original["tempo_bias"]})
                continue
            subdivisions = np.concatenate([np.linspace(start, stop, self.config.frames_per_beat, endpoint=False)
                                           for start, stop in zip(beats[:-1], beats[1:])] + [beats[-1:]])
            pooled = interval_means(raw.values, subdivisions)
            blocks = stack_beats(pooled, self.config.beats_per_block, self.config.frames_per_beat)
            ranges.append({"tempo_bias": bias, "start": offset, "stop": offset + len(blocks),
                           "beat_frames": beats.tolist(), "block_count": len(blocks)})
            seen[key] = len(ranges) - 1
            arrays.append(blocks)
            offset += len(blocks)
        configuration = json.loads(json.dumps({"extractor": asdict(self.config), "numpy_version": np.__version__,
                                               "scipy_version": scipy.__version__, "librosa_version": librosa.__version__,
                                               "sample_rate": prepared.sample_rate}))
        config_hash = hashlib.sha256(json.dumps({"configuration": configuration,
                                                "source_chroma_hash": raw.extractor_config_hash}, sort_keys=True).encode()).hexdigest()
        return RepresentationArtifact(audio.track_id, self.name, self.version, np.concatenate(arrays), config_hash,
                                      audio.checksum, {"configuration": configuration, "axes": ["block", "stacked_time_pitch"],
                                                       "block_shape": [self.config.beats_per_block * self.config.frames_per_beat, 12],
                                                       "global_chroma": global_chroma.tolist(), "tempo_ranges": ranges,
                                                       "source_chroma_config_hash": raw.extractor_config_hash,
                                                       "sample_rate": prepared.sample_rate, "source_path": str(audio.source_path),
                                                       "method": "beat_chroma_CQT_delay_blocks",
                                                       "reference": "https://arxiv.org/abs/1707.04680",
                                                       "adaptation": "CQT Chroma replaces HPCP; no fusion"})
