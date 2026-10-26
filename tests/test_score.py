from dataclasses import FrozenInstanceError
import unittest

from mirfusion.domain.models import SimilarityScore


class SimilarityScoreTest(unittest.TestCase):
    def score(self, **overrides) -> SimilarityScore:
        fields = dict(query_id="q", candidate_id="c", representation="test",
                      matcher="test", raw_score=0.5, higher_is_better=True)
        fields.update(overrides)
        return SimilarityScore(**fields)

    def test_preserves_direction_and_copies_metadata(self) -> None:
        metadata = {"config": {"metric": "euclidean"}}
        score = self.score(raw_score=2, higher_is_better=False, metadata=metadata)
        metadata["config"]["metric"] = "changed"
        self.assertEqual(score.raw_score, 2.0)
        self.assertIsInstance(score.raw_score, float)
        self.assertFalse(score.higher_is_better)
        self.assertEqual(score.metadata["config"]["metric"], "euclidean")
        with self.assertRaises(FrozenInstanceError):
            score.raw_score = 1

    def test_rejects_invalid_identity_values_direction_and_metadata(self) -> None:
        for field in ("query_id", "candidate_id", "representation", "matcher"):
            for value in ("", " ", 1, None):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.score(**{field: value})
        for value in (float("nan"), float("inf"), -float("inf"), True, "1", 1j, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.score(raw_score=value)
        for fields in ({"higher_is_better": 1}, {"metadata": []}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.score(**fields)

    def test_metadata_defaults_are_independent(self) -> None:
        first, second = self.score(), self.score()
        first.metadata["key"] = "value"
        self.assertEqual(second.metadata, {})
