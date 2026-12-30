import tempfile
import unittest
from pathlib import Path

from restart import plan_storage


class PlanStorageTests(unittest.TestCase):
    def test_plan_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "restart.db"
            plan = {"title": "Finish report", "steps": [{"title": "Outline", "done": False}]}
            plan_storage.save_plan(db, 7, plan)
            self.assertEqual(plan_storage.get_plan(db, 7), plan)
            plan_storage.delete_plan(db, 7)
            self.assertIsNone(plan_storage.get_plan(db, 7))

    def test_project_and_progress_history(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "restart.db"
            project_id = plan_storage.create_project(db, "Portfolio", "Build a small portfolio")
            plan_storage.add_project_update(db, project_id, "Collected three examples")
            self.assertEqual(plan_storage.list_projects(db)[0]["title"], "Portfolio")
            from datetime import date
            from restart import storage
            task_id = storage.add_task(db, "Draft homepage", "Creative", date(2026, 1, 1),
                                       20, project_id=project_id)
            self.assertEqual(storage.list_tasks(db)[0]["project_id"], project_id)
            self.assertEqual(plan_storage.project_updates(db, project_id)[0]["note"],
                             "Collected three examples")
            plan_storage.set_project_status(db, project_id, "completed")
            self.assertEqual(plan_storage.list_projects(db), [])
            self.assertEqual(plan_storage.list_projects(db, include_archived=True)[0]["status"], "completed")

    def test_project_quick_create_metadata_and_legacy_migration(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "restart.db"
            # Simulate a database created by the previous app version.
            con = sqlite3.connect(db)
            con.execute("""CREATE TABLE projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'active',
                target_date TEXT, created TEXT NOT NULL, updated TEXT NOT NULL)""")
            con.execute("""INSERT INTO projects(title, created, updated)
                VALUES('Older project', '2026-01-01', '2026-01-01')""")
            con.commit()
            con.close()

            existing = plan_storage.list_projects(db)[0]
            self.assertEqual(existing["kind"], "Personal goal")
            self.assertEqual(existing["stage"], "Not started")
            project_id = plan_storage.create_project(
                db, "Learn Python", kind="Learning",
                stage="Started, then paused", timeframe="This month")
            created = next(p for p in plan_storage.list_projects(db) if p["id"] == project_id)
            self.assertEqual(created["kind"], "Learning")
            self.assertEqual(created["stage"], "Started, then paused")
            self.assertEqual(created["timeframe"], "This month")


if __name__ == "__main__":
    unittest.main()
