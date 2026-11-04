import json
import subprocess
import sys

import numpy as np
from scipy.io import savemat
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mirfusion.datasets import Covers80Dataset, ManifestDataset


class Covers80DatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.entries = [[], []]
        for index in range(80):
            work = self.root / f"work_{index}"
            work.mkdir()
            for side, name in enumerate(("a", "b")):
                (work / f"{name}.mp3").write_bytes(f"audio-{index}-{name}".encode())
                self.entries[side].append(f"work_{index}/{name}")
        self.write_lists()

    def write_lists(self) -> None:
        for side in range(2):
            (self.root / f"list{side + 1}.list").write_text(
                "\n".join(self.entries[side]) + "\n", encoding="utf-8"
            )

    def test_load_and_manifest_round_trip_exclude_extra_audio(self) -> None:
        (self.root / "extra.mp3").write_bytes(b"extra")
        dataset = Covers80Dataset(self.root)
        self.assertEqual(len(dataset.tracks()), 160)
        self.assertEqual(len(dataset.groups()), 80)
        self.assertEqual(dataset.ground_truth().relevant_for("work_0/a.mp3"), ("work_0/b.mp3",))
        manifest = self.root / "manifest.json"
        dataset.save_manifest(manifest)
        document = json.loads(manifest.read_text())
        self.assertEqual(document["exclusions"], [
            {"path": "extra.mp3", "reason": "not_in_official_lists"}
        ])
        restored = ManifestDataset(manifest, self.root)
        self.assertEqual(restored.tracks(), dataset.tracks())
        self.assertEqual(restored.ground_truth(), dataset.ground_truth())
        (self.root / "work_0/a.mp3").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Checksum divergente"):
            ManifestDataset(manifest, self.root)

    def test_official_protocol_preserves_order_roles_and_list_checksums(self) -> None:
        dataset = Covers80Dataset(self.root)
        forward = dataset.reference_protocol()
        reverse = dataset.reference_protocol("list2_to_list1")
        self.assertEqual(forward.query_ids, tuple(entry + ".mp3" for entry in self.entries[0]))
        self.assertEqual(forward.candidate_ids, tuple(entry + ".mp3" for entry in self.entries[1]))
        self.assertEqual(reverse.query_ids, forward.candidate_ids)
        self.assertEqual(reverse.candidate_ids, forward.query_ids)
        checksums = dataset.source_lists
        self.assertEqual(len(checksums), 2)
        checksums[0]["checksum"] = "changed"
        self.assertNotEqual(dataset.source_lists[0]["checksum"], "changed")
        with self.assertRaises(ValueError):
            dataset.reference_protocol("invalid")

    def test_reference_audit_cli_saves_mismatches_and_refuses_score_import(self) -> None:
        reference = self.root / "reference"
        reference.mkdir()
        (reference / "coverTestLists.m").write_text("% synthetic test reference\n")
        names = [np.array(["/features/" + item + ".mat" for item in side], dtype=object)
                 for side in self.entries]
        names[1][0] = "/features/wrong/b.mat"
        matrix = reference / "cover80rslts.mat"
        savemat(matrix, {"R": np.eye(80), "l1": names[0], "l2": names[1]})
        audit = self.root / "audit.json"
        scores = self.root / "scores.parquet"
        script = Path(__file__).resolve().parents[1] / "scripts" / "validate_labrosa_reference.py"
        command = [sys.executable, str(script), "--dataset-root", str(self.root),
                   "--reference-root", str(reference), "--output", str(audit), "--scores-output", str(scores)]
        completed = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("recusada", completed.stderr)
        document = json.loads(audit.read_text())
        self.assertFalse(document["execution_attempted"])
        self.assertFalse(document["execution_verified"])
        self.assertFalse(document["matrix_audit"]["lists_match"])
        self.assertIn("coverTestLists.m", document["source_sha256"])
        self.assertFalse(scores.exists())

    def test_rejects_incomplete_lists(self) -> None:
        self.entries[0].pop()
        self.write_lists()
        with self.assertRaisesRegex(ValueError, "80 entradas"):
            Covers80Dataset(self.root)

    def test_rejects_misaligned_pairs(self) -> None:
        self.entries[1][0], self.entries[1][1] = self.entries[1][1], self.entries[1][0]
        self.write_lists()
        with self.assertRaisesRegex(ValueError, "mesma pasta"):
            Covers80Dataset(self.root)

    def test_rejects_same_recording_on_both_sides(self) -> None:
        self.entries[1][0] = self.entries[0][0]
        self.write_lists()
        with self.assertRaisesRegex(ValueError, "duplicado"):
            Covers80Dataset(self.root)

    def test_rejects_missing_audio(self) -> None:
        (self.root / "work_0/a.mp3").unlink()
        with self.assertRaises(FileNotFoundError):
            Covers80Dataset(self.root)

    def test_supports_txt_lists_and_explicit_extensions(self) -> None:
        for side in range(2):
            path = self.root / f"list{side + 1}.list"
            path.write_text("\n".join(entry + ".mp3" for entry in self.entries[side]))
            path.rename(path.with_suffix(".txt"))
        self.assertEqual(len(Covers80Dataset(self.root).tracks()), 160)


if __name__ == "__main__":
    unittest.main()
