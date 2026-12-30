import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

from restart import data, recommender, storage

MODEL = Path(__file__).parent.parent / "models" / "restart_ai.joblib"


class DataTests(unittest.TestCase):
    def test_cleaning(self):
        self.assertEqual(data.clean_text("Buy 12 Eggs!!"), "buy eggs")

    def test_anytime_expands(self):
        self.assertEqual(data.slots_of({"Times": "WE-anytime"}),
                         {f"WE-{p}" for p in data.PARTS})


class RecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = recommender.load_model(MODEL)

    def test_session_length(self):
        self.assertEqual(recommender.session_minutes(60, 10), 5)
        self.assertEqual(recommender.session_minutes(60, 3), 10)
        self.assertEqual(recommender.session_minutes(2, 0), 2)

    def test_actions(self):
        self.assertIn("introduction", recommender.first_action("Complete university assignment")[0])
        self.assertIn("shelf", recommender.first_action("cleaning the garage")[0])
        self.assertEqual(recommender.first_action("zzz"), recommender.DEFAULT_ACTION)

    def test_recommendation_is_in_the_future_and_fits(self):
        for hour in (0, 9, 16, 23):
            for day in (17, 19):  # a Thursday and a Saturday
                plan = recommender.recommend(self.bundle, "finish report", "work",
                                             now=datetime(2026, 12, day, hour, 58))
                self.assertIn(plan["slot"], plan["suitable"])
                self.assertEqual(len(plan["probabilities"]), 8)

    def test_unknown_words_are_flagged(self):
        self.assertFalse(recommender.predict(self.bundle, "qqqzzx")[1])
        self.assertTrue(recommender.predict(self.bundle, "buy milk")[1])


class StorageTests(unittest.TestCase):
    def test_lifecycle(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "t.db"
            i = storage.add_task(db, "x", "Work", date(2026, 1, 1), 20)
            storage.set_status(db, i, "postponed")
            self.assertEqual(storage.list_tasks(db)[0]["times_postponed"], 1)
            with self.assertRaises(ValueError):
                storage.set_status(db, i, "nope")
            storage.delete_task(db, i)
            self.assertEqual(storage.list_tasks(db), [])


if __name__ == "__main__":
    unittest.main()
