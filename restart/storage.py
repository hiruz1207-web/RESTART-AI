"""Local SQLite storage for tasks, habit observations and RESTART GROVE.

All user history stays in the local application database. It is not used to
retrain the public-dataset ML model.
"""
import sqlite3
from contextlib import closing
from datetime import datetime

STATUSES = ("pending", "resumed", "completed", "postponed")


def _connect(path):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL, category TEXT NOT NULL,
        postponed_since TEXT NOT NULL, minutes INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', times_postponed INTEGER NOT NULL DEFAULT 0,
        updated TEXT NOT NULL, blocker TEXT NOT NULL DEFAULT '', energy TEXT NOT NULL DEFAULT 'Okay',
        estimate_minutes INTEGER NOT NULL DEFAULT 60, actual_minutes INTEGER,
        project_id INTEGER)""")
    columns = {row[1] for row in con.execute("PRAGMA table_info(tasks)").fetchall()}
    migrations = {
        "blocker": "ALTER TABLE tasks ADD COLUMN blocker TEXT NOT NULL DEFAULT ''",
        "energy": "ALTER TABLE tasks ADD COLUMN energy TEXT NOT NULL DEFAULT 'Okay'",
        "estimate_minutes": "ALTER TABLE tasks ADD COLUMN estimate_minutes INTEGER NOT NULL DEFAULT 60",
        "actual_minutes": "ALTER TABLE tasks ADD COLUMN actual_minutes INTEGER",
        "project_id": "ALTER TABLE tasks ADD COLUMN project_id INTEGER",
    }
    for name, sql in migrations.items():
        if name not in columns:
            con.execute(sql)
    con.execute("""CREATE TABLE IF NOT EXISTS grove_profile (
        id INTEGER PRIMARY KEY CHECK (id = 1), companion_name TEXT NOT NULL DEFAULT 'Moss')""")
    con.execute("INSERT OR IGNORE INTO grove_profile (id, companion_name) VALUES (1, 'Moss')")
    con.execute("""CREATE TABLE IF NOT EXISTS grove_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, event_key TEXT NOT NULL UNIQUE,
        task_id INTEGER, event_type TEXT NOT NULL, points INTEGER NOT NULL, created TEXT NOT NULL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS task_sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, task_id INTEGER NOT NULL,
        category TEXT NOT NULL, minutes INTEGER NOT NULL,
        session_type TEXT NOT NULL DEFAULT 'restart', created TEXT NOT NULL)""")
    return con


def _run(path, sql, args=()):
    with closing(_connect(path)) as con, con:
        cur = con.execute(sql, args)
        return [dict(r) for r in cur.fetchall()] if cur.description else cur.lastrowid


def _now():
    return datetime.now().isoformat(timespec="seconds")


def add_task(path, title, category, postponed_since, minutes, blocker="", energy="Okay", estimate_minutes=60, project_id=None):
    return _run(path,
        "INSERT INTO tasks (title, category, postponed_since, minutes, updated, blocker, energy, estimate_minutes, project_id)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (title.strip(), category.strip(), postponed_since.isoformat(), int(minutes), _now(),
         blocker.strip(), energy.strip(), int(estimate_minutes), project_id))


def list_tasks(path):
    return _run(path, "SELECT * FROM tasks ORDER BY status = 'completed', postponed_since, id")


def set_status(path, task_id, status, actual_minutes=None):
    if status not in STATUSES:
        raise ValueError(f"unknown status: {status}")
    timestamp = _now()
    with closing(_connect(path)) as con, con:
        if status == "completed" and actual_minutes is not None:
            con.execute("UPDATE tasks SET status=?, actual_minutes=?, updated=? WHERE id=?",
                        (status, max(1, int(actual_minutes)), timestamp, task_id))
        else:
            con.execute("UPDATE tasks SET status=?, times_postponed=times_postponed+?, updated=? WHERE id=?",
                        (status, int(status == "postponed"), timestamp, task_id))
        points = 12 if status == "resumed" else 20 if status == "completed" else 0
        if points:
            con.execute("INSERT OR IGNORE INTO grove_events (event_key, task_id, event_type, points, created) VALUES (?, ?, ?, ?, ?)",
                        (f"{task_id}:{status}:{timestamp}", task_id, status, points, timestamp))


def log_session(path, task_id, category, minutes, session_type="restart"):
    _run(path, "INSERT INTO task_sessions (task_id, category, minutes, session_type, created) VALUES (?, ?, ?, ?, ?)",
         (int(task_id), category, max(1, int(minutes)), session_type, _now()))


def habit_insights(path):
    with closing(_connect(path)) as con:
        sessions = [dict(r) for r in con.execute(
            "SELECT category, minutes, session_type, created FROM task_sessions ORDER BY created DESC").fetchall()]
        completed = [dict(r) for r in con.execute(
            "SELECT category, estimate_minutes, actual_minutes, updated FROM tasks "
            "WHERE status='completed' AND actual_minutes IS NOT NULL ORDER BY updated DESC").fetchall()]
        postponed = con.execute("SELECT COUNT(*) FROM tasks WHERE times_postponed > 0").fetchone()[0]
    return {"sessions": sessions, "completed": completed, "postponed_tasks": int(postponed)}


def duration_baseline(path, category):
    """Return median user-reported completion duration only with >=3 observations."""
    with closing(_connect(path)) as con:
        rows = con.execute("SELECT actual_minutes FROM tasks WHERE status='completed' AND actual_minutes IS NOT NULL AND lower(category)=lower(?)",
                           (category,)).fetchall()
    values = [int(r[0]) for r in rows if r[0]]
    if len(values) < 3:
        return None, len(values)
    values.sort()
    mid = len(values) // 2
    median = values[mid] if len(values) % 2 else round((values[mid - 1] + values[mid]) / 2)
    return median, len(values)


def delete_task(path, task_id):
    with closing(_connect(path)) as con, con:
        con.execute("DELETE FROM task_sessions WHERE task_id=?", (task_id,))
        con.execute("DELETE FROM tasks WHERE id=?", (task_id,))


def get_grove(path):
    with closing(_connect(path)) as con:
        profile = con.execute("SELECT companion_name FROM grove_profile WHERE id=1").fetchone()
        totals = con.execute("SELECT COALESCE(SUM(points),0) AS points, COUNT(*) AS moments FROM grove_events").fetchone()
        events = con.execute("SELECT event_type, points, created FROM grove_events ORDER BY id DESC LIMIT 6").fetchall()
        return {"name": profile["companion_name"], "points": int(totals["points"]),
                "moments": int(totals["moments"]), "recent": [dict(r) for r in events]}


def set_companion_name(path, name):
    clean = name.strip()[:24] or "Moss"
    _run(path, "UPDATE grove_profile SET companion_name=? WHERE id=1", (clean,))
    return clean
