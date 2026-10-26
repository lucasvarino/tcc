from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import warnings

import numpy as np

from mirfusion.domain.models import AudioArtifact
from mirfusion.domain.protocols import RepresentationExtractor
from mirfusion.preprocessing import CanonicalPreprocessingConfig, CanonicalPreprocessor
from mirfusion.representations import MFCCConfig, MFCCExtractor
from mirfusion.representations.mfcc.spectral import (
    _analysis_window, _dct_basis, _hz_to_mel, _mel_filterbank,
    _mel_to_hz, _power_spectrum, _power_to_db,
)


def audio_artifact(samples: np.ndarray, sample_rate: int = 16000) -> AudioArtifact:
    return AudioArtifact("a", np.asarray(samples).reshape(-1, 1), sample_rate, Path("a.wav"), "source-checksum")


class MFCCConfigTest(unittest.TestCase):
    def test_rejects_invalid_configuration(self) -> None:
        cases = (
            {"n_mfcc": 0}, {"n_mfcc": 129}, {"n_fft": 1}, {"n_fft": True},
            {"n_fft": 2.5}, {"hop_length": 0}, {"hop_length": False},
            {"n_mels": -1}, {"win_length": 0}, {"win_length": 2049},
            {"window": "rectangular"}, {"center": 1}, {"mel_scale": "unknown"},
            {"mel_norm": "ortho"}, {"fmin": -1}, {"fmin": float("nan")},
            {"fmax": 0}, {"fmax": float("inf")}, {"fmin": 100, "fmax": 50},
            {"amin": 0}, {"amin": True}, {"top_db": -1}, {"top_db": float("nan")},
        )
        for fields in cases:
            with self.subTest(fields=fields):
                with self.assertRaises(ValueError):
                    MFCCConfig(**fields)

    def test_nyquist_and_empty_filters_fail_before_extraction(self) -> None:
        audio = audio_artifact(np.ones(4096))
        for config in (MFCCConfig(fmax=8001), MFCCConfig(fmin=8000), MFCCConfig(n_fft=32)):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    MFCCExtractor(config).extract(audio)


class MFCCNumericsTest(unittest.TestCase):
    def test_mel_scales_have_known_anchors_and_round_trip(self) -> None:
        frequencies = np.array([0.0, 200.0 / 3.0, 1000.0, 6400.0, 8000.0])
        np.testing.assert_allclose(_hz_to_mel(frequencies, "slaney")[:4], [0, 1, 15, 42], atol=1e-13)
        self.assertAlmostEqual(float(_hz_to_mel(np.array([1000.0]), "htk")[0]), 999.9855371396244)
        for scale in ("slaney", "htk"):
            np.testing.assert_allclose(_mel_to_hz(_hz_to_mel(frequencies, scale), scale), frequencies, atol=1e-10)

    def test_periodic_window_and_centered_window_padding(self) -> None:
        config = MFCCConfig(n_fft=8, win_length=4)
        np.testing.assert_allclose(_analysis_window(config), [0, 0, 0, 0.5, 1, 0.5, 0, 0], atol=1e-15)
        np.testing.assert_allclose(_analysis_window(replace(config, window="hamming")),
                                   [0, 0, 0.08, 0.54, 1, 0.54, 0, 0], atol=1e-15)
        np.testing.assert_array_equal(_analysis_window(replace(config, win_length=1)),
                                      [0, 0, 0, 1, 0, 0, 0, 0])

    def test_power_matches_direct_dft_without_fft_normalization(self) -> None:
        # Uma soma DFT independente verifica fase, janela e escala de potência.
        config = MFCCConfig(n_fft=8, hop_length=8, center=False)
        signal = np.array([0, 1, -2, 3, -1, 0.5, 2, -0.5], dtype=np.float64)
        expected = []
        for k in range(5):
            total = 0j
            for n in range(8):
                window = 0.5 - 0.5 * np.cos(2 * np.pi * n / 8)
                total += signal[n] * window * np.exp(-2j * np.pi * k * n / 8)
            expected.append(abs(total) ** 2)
        np.testing.assert_allclose(_power_spectrum(signal, config)[:, 0], expected, atol=1e-13)

    def test_dct_is_orthonormal_and_keeps_c0(self) -> None:
        basis = _dct_basis(32, 32)
        np.testing.assert_allclose(basis @ basis.T, np.eye(32), atol=1e-14)
        result = basis @ np.ones(32)
        self.assertAlmostEqual(result[0], np.sqrt(32))
        np.testing.assert_allclose(result[1:], 0, atol=1e-13)

    def test_log_floor_reference_and_global_clipping(self) -> None:
        power = np.array([[0, 1e-12, 1], [1e-8, 100, 1e4]])
        np.testing.assert_allclose(_power_to_db(power, MFCCConfig(top_db=None)),
                                   [[-100, -100, 0], [-80, 20, 40]])
        np.testing.assert_allclose(_power_to_db(power, MFCCConfig(top_db=80)),
                                   [[-40, -40, 0], [-40, 20, 40]])

    def test_gain_changes_only_c0_when_floor_and_clipping_do_not_intervene(self) -> None:
        signal = np.random.default_rng(7).normal(0, 0.1, 4096).astype(np.float32)
        extractor = MFCCExtractor(MFCCConfig(top_db=None))
        base = extractor.extract(audio_artifact(signal)).values
        louder = extractor.extract(audio_artifact(signal * 2)).values
        expected = np.zeros_like(base)
        expected[0] = 20 * np.log10(2) * np.sqrt(extractor.config.n_mels)
        np.testing.assert_allclose(louder - base, expected, atol=1e-10)


class MFCCExtractorTest(unittest.TestCase):
    def test_silence_has_analytical_c0_and_finite_remaining_coefficients(self) -> None:
        artifact = MFCCExtractor().extract(audio_artifact(np.zeros(4096)))
        self.assertEqual(artifact.values.shape, (20, 9))
        self.assertEqual(artifact.values.dtype, np.float64)
        np.testing.assert_allclose(artifact.values[0], -100 * np.sqrt(128), atol=1e-12)
        np.testing.assert_allclose(artifact.values[1:], 0, atol=2e-12)
        self.assertTrue(np.isfinite(artifact.values).all())

    def test_short_audio_and_frame_counts_for_even_and_odd_fft(self) -> None:
        for n_fft in (2048, 2049):
            for length in (1, 511, 512, 4096):
                for center in (True, False):
                    with self.subTest(n_fft=n_fft, length=length, center=center):
                        extractor = MFCCExtractor(MFCCConfig(n_fft=n_fft, center=center))
                        audio = audio_artifact(np.ones(length))
                        if not center and length < n_fft:
                            with self.assertRaises(ValueError):
                                extractor.extract(audio)
                        else:
                            padded_length = length + (2 * (n_fft // 2) if center else 0)
                            frames = 1 + (padded_length - n_fft) // 512
                            self.assertEqual(extractor.extract(audio).values.shape, (20, frames))

    def test_composes_canonical_mono_and_normalization_without_mutating_audio(self) -> None:
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 0.2, (4096, 2)).astype(np.float32)
        audio = AudioArtifact("a", samples, 16000, Path("a.wav"), "checksum")
        preprocessing = CanonicalPreprocessingConfig(normalize_amplitude=True)
        extractor = MFCCExtractor(preprocessing_config=preprocessing)
        actual = extractor.extract(audio)
        prepared = CanonicalPreprocessor(preprocessing).process(audio)
        expected = MFCCExtractor().extract(prepared)
        np.testing.assert_array_equal(actual.values, expected.values)
        np.testing.assert_array_equal(audio.samples, samples)
        self.assertEqual(actual.metadata["configuration"]["canonical_preprocessing"], asdict(preprocessing))
        with self.assertRaises(ValueError):
            actual.values[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "mono"):
            MFCCExtractor(preprocessing_config=CanonicalPreprocessingConfig(mono=False)).extract(audio)

    def test_preserves_source_identity_and_records_effective_conventions(self) -> None:
        audio = audio_artifact(np.ones(4096))
        extractor: RepresentationExtractor = MFCCExtractor()
        artifact = extractor.extract(audio)
        self.assertEqual(artifact.track_id, audio.track_id)
        self.assertEqual(artifact.audio_checksum, audio.checksum)
        self.assertEqual(artifact.representation_name, extractor.name)
        self.assertEqual(artifact.representation_version, extractor.version)
        self.assertEqual(artifact.metadata["sample_rate"], 16000)
        self.assertEqual(artifact.metadata["window_seconds"], 0.128)
        self.assertEqual(artifact.metadata["hop_seconds"], 0.032)
        self.assertEqual(artifact.metadata["fmax"], 8000)
        self.assertFalse(artifact.metadata["resampled"])
        self.assertEqual(artifact.metadata["axes"], ["coefficient", "frame"])
        serialized = json.dumps(artifact.metadata["configuration"], sort_keys=True, separators=(",", ":"))
        self.assertEqual(artifact.extractor_config_hash, hashlib.sha256(serialized.encode()).hexdigest())
        json.dumps(artifact.metadata, allow_nan=False)

    def test_hash_identifies_configuration_preprocessing_rate_and_upstream_pcm(self) -> None:
        signal = np.random.default_rng(1).normal(0, 0.1, 4096).astype(np.float32)
        audio = audio_artifact(signal)
        base = MFCCExtractor().extract(audio)
        self.assertEqual(base.extractor_config_hash, MFCCExtractor().extract(audio).extractor_config_hash)
        variations = (
            MFCCExtractor(MFCCConfig(hop_length=256)).extract(audio),
            MFCCExtractor(preprocessing_config=CanonicalPreprocessingConfig(normalize_amplitude=True)).extract(audio),
            MFCCExtractor().extract(audio_artifact(signal, sample_rate=22050)),
            MFCCExtractor().extract(audio_artifact(signal * 0.5)),
        )
        for artifact in variations:
            self.assertNotEqual(base.extractor_config_hash, artifact.extractor_config_hash)


@unittest.skipUnless(importlib.util.find_spec("librosa"), 'Instale o extra de testes: pip install -e ".[test]"')
class MFCCReferenceTest(unittest.TestCase):
    """Referência independente instalada, nunca chamada pelo extractor."""

    def test_matches_librosa_011_across_signals_and_conventions(self) -> None:
        import librosa

        self.assertEqual(librosa.__version__, "0.11.0")
        rng = np.random.default_rng(5)
        length = 4096
        time = np.arange(length) / 16000
        signals = (
            np.zeros(length),
            np.pad(np.ones(1), (1536, length - 1537)),
            np.sin(2 * np.pi * 440 * time),
            rng.normal(0, 0.1, length),
            np.concatenate([np.zeros(length // 2), rng.normal(0, 0.1, length // 2)]),
        )
        configs = (
            MFCCConfig(),
            MFCCConfig(center=False, win_length=1024, window="hamming", top_db=None),
            MFCCConfig(n_fft=2049, hop_length=257, n_mfcc=13, n_mels=40,
                       mel_scale="htk", mel_norm=None, fmin=50, fmax=7000, top_db=60),
        )
        for signal in signals:
            for config in configs:
                with self.subTest(config=config, signal_max=float(np.max(np.abs(signal)))):
                    audio = audio_artifact(signal)
                    actual = MFCCExtractor(config).extract(audio).values
                    # Mesma precisão declarada: a referência usa basis float64,
                    # em vez da quantização float32 padrão dos filtros de librosa.
                    mel = librosa.feature.melspectrogram(
                        y=audio.samples[:, 0].astype(np.float64), sr=16000,
                        n_fft=config.n_fft, hop_length=config.hop_length,
                        win_length=config.win_length, window=config.window,
                        center=config.center, pad_mode="constant", power=2.0,
                        n_mels=config.n_mels, fmin=config.fmin, fmax=config.fmax,
                        htk=config.mel_scale == "htk", norm=config.mel_norm, dtype=np.float64,
                    )
                    expected = librosa.feature.mfcc(
                        S=librosa.power_to_db(mel, ref=1.0, amin=config.amin, top_db=config.top_db),
                        n_mfcc=config.n_mfcc, dct_type=2, norm="ortho", lifter=0,
                    )
                    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)

    def test_filterbank_matches_librosa_for_both_mel_scales_and_odd_fft(self) -> None:
        import librosa

        for scale in ("slaney", "htk"):
            for norm in ("slaney", None):
                config = MFCCConfig(n_fft=2049, n_mels=40, fmin=20, fmax=7500, mel_scale=scale, mel_norm=norm)
                expected = librosa.filters.mel(sr=16000, n_fft=config.n_fft,
                                               n_mels=config.n_mels, fmin=config.fmin, fmax=config.fmax,
                                               htk=scale == "htk", norm=norm, dtype=np.float64)
                np.testing.assert_allclose(_mel_filterbank(config, 16000), expected, rtol=1e-12, atol=1e-14)

    def test_short_signal_matches_librosa_padding(self) -> None:
        import librosa

        audio = audio_artifact(np.array([0.25]))
        actual = MFCCExtractor().extract(audio).values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            expected = librosa.feature.mfcc(y=audio.samples[:, 0].astype(np.float64), sr=16000, dtype=np.float64)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
