"""Contrato básico da identidade de gravações e grupos de versões."""

import unittest
from pathlib import Path

from mirfusion.domain.models import Track


class TrackTest(unittest.TestCase):
    def test_versions_share_work_but_have_distinct_recording_ids(self) -> None:
        first = Track("recording_a", Path("data/a.mp3"), "work_001")
        second = Track("recording_b", Path("data/b.mp3"), "work_001")

        self.assertEqual(first.work_id, second.work_id)
        self.assertNotEqual(first.track_id, second.track_id)
        self.assertNotEqual(first, second)

    def test_metadata_defaults_are_not_shared_between_tracks(self) -> None:
        first = Track("recording_a", Path("data/a.mp3"), "work_001")
        second = Track("recording_b", Path("data/b.mp3"), "work_001")

        first.metadata["artist"] = "Artist A"

        self.assertEqual(second.metadata, {})


if __name__ == "__main__":
    unittest.main()
