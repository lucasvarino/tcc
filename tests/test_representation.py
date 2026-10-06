from dataclasses import FrozenInstanceError
from pathlib import Path
import unittest

import numpy as np

from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from mirfusion.domain.protocols import RepresentationExtractor


class FakeExtractor:
    """Implementação estrutural: não precisa herdar do Protocol."""

    @property
    def name(self) -> str:
        return "fake"

    @property
    def version(self) -> str:
        return "1"

    def extract(self, audio: AudioArtifact) -> RepresentationArtifact:
        return RepresentationArtifact(
            track_id=audio.track_id,
            representation_name=self.name,
            representation_version=self.version,
            values=np.mean(audio.samples, axis=0),
            extractor_config_hash="fake-config-hash",
            audio_checksum=audio.checksum,
            metadata={"sample_rate": audio.sample_rate},
        )


class RepresentationTest(unittest.TestCase):
    def artifact(self, values: np.ndarray, **overrides) -> RepresentationArtifact:
        fields = dict(
            track_id="a", representation_name="test", representation_version="1",
            values=values, extractor_config_hash="config-hash", audio_checksum="audio-hash",
        )
        fields.update(overrides)
        return RepresentationArtifact(**fields)

    def test_preserves_shapes_and_numeric_dtypes(self) -> None:
        for shape in ((20, 8), (12, 8), (768,), (8, 768), (2, 3, 4)):
            for dtype in (np.float32, np.float64, np.int16):
                with self.subTest(shape=shape, dtype=dtype):
                    values = np.ones(shape, dtype=dtype)
                    artifact = self.artifact(values)
                    self.assertEqual(artifact.values.shape, shape)
                    self.assertEqual(artifact.values.dtype, dtype)
                    np.testing.assert_array_equal(artifact.values, values)

    def test_owns_values_and_prevents_accidental_writes(self) -> None:
        values = np.ones((12, 4), dtype=np.float32)
        artifact = self.artifact(values)
        values[:] = 0
        np.testing.assert_array_equal(artifact.values, np.ones((12, 4)))
        with self.assertRaises(ValueError):
            artifact.values[0, 0] = 0
        with self.assertRaises(FrozenInstanceError):
            artifact.track_id = "b"

    def test_rejects_empty_scalar_non_numeric_and_non_finite_values(self) -> None:
        cases = (
            np.array(1.0), np.array([]), np.zeros((12, 0)),
            np.array([np.nan]), np.array([np.inf]), np.array([-np.inf]),
            np.array(["1"]), np.array([True]), np.array([1 + 2j]),
            np.array([object()], dtype=object),
        )
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    self.artifact(values)

    def test_rejects_missing_identity_and_provenance(self) -> None:
        for field in (
            "track_id", "representation_name", "representation_version",
            "extractor_config_hash", "audio_checksum",
        ):
            for invalid in ("", "  ", None, 1):
                with self.subTest(field=field, invalid=invalid):
                    with self.assertRaisesRegex(ValueError, field):
                        self.artifact(np.ones(3), **{field: invalid})

    def test_copies_nested_metadata(self) -> None:
        metadata = {"axes": ["coefficients", "frames"], "config": {"hop_length": 512}}
        artifact = self.artifact(np.ones((20, 4)), metadata=metadata)
        metadata["axes"][0] = "changed"
        metadata["config"]["hop_length"] = 256
        self.assertEqual(artifact.metadata["axes"], ["coefficients", "frames"])
        self.assertEqual(artifact.metadata["config"]["hop_length"], 512)

    def test_default_metadata_is_independent(self) -> None:
        first = self.artifact(np.ones(3))
        second = self.artifact(np.ones(3))
        first.metadata["key"] = "value"
        self.assertEqual(second.metadata, {})

    def test_rejects_invalid_metadata(self) -> None:
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.artifact(np.ones(3), metadata=[])

    def test_extractor_contract_with_synthetic_audio(self) -> None:
        audio = AudioArtifact("a", np.ones((16, 1)), 8000, Path("a.wav"), "audio-hash")
        extractor: RepresentationExtractor = FakeExtractor()
        artifact = extractor.extract(audio)
        self.assertEqual(artifact.track_id, audio.track_id)
        self.assertEqual(artifact.audio_checksum, audio.checksum)
        self.assertEqual(artifact.representation_name, extractor.name)
        self.assertEqual(artifact.representation_version, extractor.version)
        self.assertEqual(artifact.extractor_config_hash, "fake-config-hash")
        self.assertEqual(artifact.metadata, {"sample_rate": 8000})
        np.testing.assert_array_equal(artifact.values, np.ones(1))
        np.testing.assert_array_equal(audio.samples, np.ones((16, 1)))


if __name__ == "__main__":
    unittest.main()
