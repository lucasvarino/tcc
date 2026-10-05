import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mirfusion.datasets import ManifestDataset


class ManifestDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for name in ("a.mp3", "b.mp3", "c.mp3"):
            (self.root / name).touch()
        self.manifest = self.root / "manifest.json"
        self.records = [
            {"track_id": "a", "work_id": "work_1", "path": "a.mp3"},
            {"track_id": "b", "work_id": "work_1", "path": "b.mp3"},
            {"track_id": "c", "work_id": "work_2", "path": "c.mp3"},
        ]

    def load(self) -> ManifestDataset:
        self.manifest.write_text(json.dumps({"tracks": self.records}), encoding="utf-8")
        return ManifestDataset(self.manifest, self.root)

    def test_groups_and_ground_truth_exclude_self_and_unrelated_works(self) -> None:
        dataset = self.load()
        self.assertEqual(dataset.groups(), {"work_1": ["a", "b"], "work_2": ["c"]})
        self.assertEqual(dataset.ground_truth().relevant_for("a"), ("b",))
        self.assertEqual(dataset.ground_truth().relevant_for("b"), ("a",))
        self.assertEqual(dataset.ground_truth().relevant_for("c"), ())
        self.assertEqual(dataset.tracks()[0].path, (self.root / "a.mp3").resolve())
        with self.assertRaises(KeyError):
            dataset.ground_truth().relevant_for("unknown")

    def test_rejects_duplicate_ids(self) -> None:
        self.records[1]["track_id"] = "a"
        with self.assertRaisesRegex(ValueError, "track_id duplicado"):
            self.load()

    def test_rejects_duplicate_audio(self) -> None:
        self.records[1]["path"] = "a.mp3"
        with self.assertRaisesRegex(ValueError, "áudio duplicado"):
            self.load()

    def test_rejects_missing_audio(self) -> None:
        self.records[0]["path"] = "missing.mp3"
        with self.assertRaises(FileNotFoundError):
            self.load()

    def test_rejects_paths_outside_root(self) -> None:
        for path in ("../outside.mp3", str(self.root / "a.mp3")):
            with self.subTest(path=path):
                self.records[0]["path"] = path
                with self.assertRaisesRegex(ValueError, "dentro da raiz"):
                    self.load()

    def test_rejects_invalid_records(self) -> None:
        for key, value in (("track_id", ""), ("work_id", None), ("metadata", [])):
            with self.subTest(key=key):
                self.records[0] = {"track_id": "a", "work_id": "work_1", "path": "a.mp3", key: value}
                with self.assertRaises(ValueError):
                    self.load()

    def test_rejects_empty_manifest(self) -> None:
        self.records = []
        with self.assertRaisesRegex(ValueError, "vazio"):
            self.load()


if __name__ == "__main__":
    unittest.main()
