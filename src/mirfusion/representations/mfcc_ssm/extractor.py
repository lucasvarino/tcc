"""MFCC em blocos de batidas e autossimilaridade, sem lógica de matching."""

from dataclasses import asdict
import hashlib
import json

import librosa
import numpy as np
import scipy
from scipy.sparse import csr_matrix

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from mirfusion.preprocessing import CanonicalPreprocessingConfig, CanonicalPreprocessor
from mirfusion.representations.mfcc.config import MFCCConfig
from mirfusion.representations.mfcc.spectral import _analysis_window, _dct_basis, _mel_filterbank
from .config import MFCCSSMConfig
from .shape import pack_symmetric, resized_ssm


def dense_window_mfcc(signal: np.ndarray, sample_rate: int, window: int, hop: int, batch_frames: int) -> np.ndarray:
    """MFCC manual existente com memória limitada por lotes de FFT.

    O clipping de 80 dB usa o máximo global, não máximos separados por lote.
    A multiplicação Mel esparsa é equivalente ao banco triangular denso.
    """
    fft_size = 1 << (window - 1).bit_length()
    config = MFCCConfig(n_fft=fft_size, win_length=window, hop_length=hop, center=False)
    filters = csr_matrix(_mel_filterbank(config, sample_rate))
    frames = np.lib.stride_tricks.sliding_window_view(signal, window)[::hop]
    mel_db = np.empty((config.n_mels, len(frames)), dtype=np.float64)
    analysis_window = _analysis_window(MFCCConfig(n_fft=window, win_length=window))
    for start in range(0, len(frames), batch_frames):
        stop = min(start + batch_frames, len(frames))
        power = np.abs(scipy.fft.rfft(frames[start:stop] * analysis_window, n=fft_size, axis=1, workers=1)) ** 2
        mel_db[:, start:stop] = 10 * np.log10(np.maximum(config.amin, filters @ power.T))
    np.maximum(mel_db, mel_db.max() - config.top_db, out=mel_db)
    return _dct_basis(config.n_mfcc, config.n_mels) @ mel_db


class MFCCSSMExtractor:
    def __init__(self, config: MFCCSSMConfig | None = None) -> None:
        self.config = config if config is not None else MFCCSSMConfig()

    @property
    def name(self) -> str:
        return "mfcc_ssm"

    @property
    def version(self) -> str:
        return "1.0.0"

    def extract(self, audio: AudioArtifact) -> RepresentationArtifact:
        prepared = CanonicalPreprocessor().process(audio)
        signal = prepared.samples[:, 0].astype(np.float64)
        if not np.any(signal):
            raise ValueError("MFCC SSM requer áudio não silencioso e batidas detectáveis.")
        onset = librosa.onset.onset_strength(y=signal, sr=prepared.sample_rate,
                                             hop_length=self.config.beat_hop_length)
        features, ranges, seen = [], [], {}
        offset = 0
        for bias in self.config.tempo_biases:
            _, beat_frames = librosa.beat.beat_track(onset_envelope=onset, sr=prepared.sample_rate,
                                                    hop_length=self.config.beat_hop_length,
                                                    start_bpm=bias, tightness=self.config.beat_tightness,
                                                    trim=True)
            beats = librosa.frames_to_samples(beat_frames, hop_length=self.config.beat_hop_length)
            if len(beats) <= self.config.beats_per_block:
                raise ValueError(f"Batidas insuficientes para bias={bias}: {len(beats)}.")
            beat_key = tuple(beats.tolist())
            if beat_key in seen:
                previous = ranges[seen[beat_key]]
                ranges.append({**previous, "tempo_bias": bias, "duplicate_of_bias": previous["tempo_bias"]})
                continue
            window = int(round(float(np.mean(np.diff(beats)))))
            hop = max(1, int(round(window / self.config.windows_per_beat)))
            if window < 256 or len(signal) < window:
                raise ValueError("Janela de batida incompatível com extração MFCC.")
            mfcc = dense_window_mfcc(signal, prepared.sample_rate, window, hop, self.config.fft_batch_frames)
            descriptors = []
            for start_sample, end_sample in zip(beats[:-self.config.beats_per_block], beats[self.config.beats_per_block:]):
                first = int(np.ceil(start_sample / hop))
                stop = min(mfcc.shape[1], int(np.floor((end_sample - window) / hop)) + 1)
                if stop - first < 2:
                    raise ValueError("Bloco de batidas não contém janelas MFCC suficientes.")
                descriptors.append(pack_symmetric(resized_ssm(mfcc[:, first:stop].T, self.config.image_size)))
            values = np.asarray(descriptors, dtype=np.float32)
            ranges.append({"tempo_bias": bias, "start": offset, "stop": offset + len(values),
                           "beat_samples": beats.tolist(), "window_samples": window, "hop_samples": hop,
                           "fft_size": 1 << (window - 1).bit_length(), "block_count": len(values)})
            seen[beat_key] = len(ranges) - 1
            features.append(values)
            offset += len(values)
        configuration = {"extractor": asdict(self.config), "canonical_preprocessing": asdict(CanonicalPreprocessingConfig()),
                         "mfcc": {"n_mfcc": 20, "n_mels": 128, "mel_scale": "slaney", "window": "hann_periodic",
                                  "center": False, "fft_size": "next_power_of_two_window", "fft_padding": "right_zeros", "dct": "II_ortho", "top_db": 80., "includes_c0": True},
                         "ssm_resize": "bilinear_align_corners_no_antialiasing",
                         "numpy_version": np.__version__, "scipy_version": scipy.__version__, "librosa_version": librosa.__version__}
        configuration = json.loads(json.dumps(configuration))
        pcm_hash = hashlib.sha256(np.asarray(audio.samples, dtype="<f4", order="C").tobytes()).hexdigest()
        digest = hashlib.sha256(json.dumps({"configuration": configuration, "sample_rate": audio.sample_rate,
                                            "input_pcm_checksum": pcm_hash}, sort_keys=True).encode()).hexdigest()
        return RepresentationArtifact(audio.track_id, self.name, self.version, np.concatenate(features), digest,
                                      audio.checksum, {"configuration": configuration,
                                                       "axes": ["block", "weighted_ssm_upper_triangle"],
                                                       "tempo_ranges": ranges, "sample_rate": prepared.sample_rate,
                                                       "input_pcm_checksum": pcm_hash,
                                                       "source_path": str(audio.source_path),
                                                       "method": "paper_based_Tralie_Bendich_2015",
                                                       "reference": "https://arxiv.org/abs/1507.05143"})
