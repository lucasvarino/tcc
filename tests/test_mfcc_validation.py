import importlib.util
import unittest

import numpy as np

from scripts.validate_mfcc import comparison, other_reference_checks
from mirfusion.representations import MFCCConfig
from mirfusion.representations.mfcc.spectral import _analysis_window, _dct_basis, _power_spectrum


class ComparisonTest(unittest.TestCase):
    def test_accepts_roundoff_and_records_scale_and_count(self) -> None:
        reference = np.array([[100.0, -10.0], [1.0, 0.0]])
        result = comparison(reference + 1e-13, reference)
        self.assertTrue(result["passed"])
        self.assertEqual(result["values_compared"], 4)
        self.assertLess(result["relative_max_error_global"], 2e-15)
        self.assertLess(result["maximum_tolerance_ratio"], 1)

    def test_rejects_error_exceeding_tolerance_even_near_zero(self) -> None:
        result = comparison(np.array([1e-8]), np.array([0.0]))
        self.assertFalse(result["passed"])
        self.assertIsNone(result["relative_max_error_global"])
        self.assertIsNone(result["normalized_rmse"])
        self.assertEqual(result["maximum_tolerance_ratio"], 10)

    def test_rejects_different_shapes_instead_of_broadcasting(self) -> None:
        self.assertFalse(comparison(np.ones((20, 2)), np.ones((20, 1)))["passed"])

    def test_rejects_nonfinite_arrays(self) -> None:
        for value in (np.nan, np.inf, -np.inf):
            self.assertFalse(comparison(np.array([value]), np.array([value]))["passed"])


@unittest.skipUnless(
    all(importlib.util.find_spec(package) for package in ("python_speech_features", "speechpy")),
    'Instale as referências com pip install -e ".[test]"',
)
class AdditionalReferencesTest(unittest.TestCase):
    def test_shared_stages_match_references_on_noise_and_silence(self) -> None:
        length = 8193  # Exercita o frame parcial que PSF preenche e SpeechPy descarta.
        signals = (
            np.random.default_rng(42).normal(0, 0.1, length),
            np.zeros(length),
        )
        for index, signal in enumerate(signals):
            with self.subTest(signal=index):
                results = other_reference_checks(signal, 16000)
                self.assertEqual(set(results), {
                    "python_speech_features_shared_core", "speechpy_dct", "speechpy_framing_window_power",
                })
                for name, result in results.items():
                    with self.subTest(reference=name):
                        self.assertTrue(result["passed"], result)
                self.assertEqual(results["python_speech_features_shared_core"]["reference_tail_frames_excluded"], 1)
                self.assertEqual(results["speechpy_framing_window_power"]["manual_tail_frames_excluded"], 1)

    def test_psf_tone_with_identical_window_samples_isolates_log_sensitivity(self) -> None:
        # PSF usa log natural sem piso para energias positivas. Bandas quase
        # silenciosas amplificam diferenças ~eps entre duas gerações de Hann.
        # Dar exatamente a mesma janela à referência isola FFT/framing/DCT;
        # a janela continua validada independentemente contra librosa/SpeechPy.
        import python_speech_features as psf

        config = MFCCConfig(n_mels=40, center=False, top_db=None)
        signal = np.sin(2 * np.pi * 440 * np.arange(8193) / 16000)
        filters = psf.get_filterbanks(40, 2048, 16000, 50, 8000)
        energies = filters @ (_power_spectrum(signal, config) / config.n_fft)
        actual = _dct_basis(20, 40) @ np.log(np.where(energies == 0, np.finfo(float).eps, energies))
        expected = psf.mfcc(
            signal, samplerate=16000, winlen=2048 / 16000, winstep=512 / 16000,
            numcep=20, nfilt=40, nfft=2048, lowfreq=50, highfreq=8000,
            preemph=0, ceplifter=0, appendEnergy=False,
            winfunc=lambda length: _analysis_window(config),
        ).T[:, :actual.shape[1]]
        result = comparison(actual, expected)
        self.assertTrue(result["passed"], result)


if __name__ == "__main__":
    unittest.main()
