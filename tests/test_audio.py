import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from mirfusion.domain.models import AudioArtifact, Track
from mirfusion.preprocessing import AudioLoader


class AudioTest(unittest.TestCase):
    def test_reads_pcm_preserving_channels_rate_and_source_checksum(self) -> None:
        with TemporaryDirectory() as directory:
            for channels in (1, 2):
                with self.subTest(channels=channels):
                    path = Path(directory) / "sample.wav"
                    samples = np.linspace(-0.5, 0.5, 800 * channels, dtype=np.float32).reshape(800, channels)
                    sf.write(path, samples, 8000, subtype="FLOAT")
                    audio = AudioLoader().load(Track("a", path, "work"))
                    np.testing.assert_array_equal(audio.samples, samples)
                    self.assertEqual(audio.sample_rate, 8000)
                    self.assertEqual(audio.duration_seconds, 0.1)
                    self.assertEqual(audio.track_id, "a")
                    self.assertEqual(audio.source_path, path.resolve())
                    self.assertEqual(audio.checksum, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_artifact_owns_samples_and_prevents_accidental_writes(self) -> None:
        samples = np.ones((4, 1), dtype=np.float32)
        audio = AudioArtifact("a", samples, 8000, Path("a.wav"), "checksum")
        samples[:] = 0
        np.testing.assert_array_equal(audio.samples, np.ones((4, 1)))
        with self.assertRaises(ValueError):
            audio.samples[0, 0] = 0

    def test_rejects_invalid_audio(self) -> None:
        cases = [(np.zeros((0, 1)), 8000), (np.zeros((4, 0)), 8000),
                 (np.zeros(4), 8000), (np.array([[np.nan]]), 8000),
                 (np.array([[np.inf]]), 8000), (np.zeros((4, 1)), 0),
                 (np.zeros((4, 1)), True)]
        for samples, rate in cases:
            with self.subTest(shape=samples.shape, rate=rate):
                with self.assertRaises(ValueError):
                    AudioArtifact("a", samples, rate, Path("a.wav"), "checksum")

    def test_missing_file_raises(self) -> None:
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                AudioLoader().load(Track("a", Path(directory) / "missing.wav", "work"))

    def test_corrupt_file_raises(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.wav"
            path.write_bytes(b"not audio")
            with self.assertRaises(sf.LibsndfileError):
                AudioLoader().load(Track("a", path, "work"))


if __name__ == "__main__":
    unittest.main()
