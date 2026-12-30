"""Persistence for task plans and longer-running projects."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime


def _connect(path):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS task_plans (
        task_id INTEGER PRIMARY KEY, plan_json TEXT NOT NULL, updated TEXT NOT NULL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS projects (
        id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'active',
        target_date TEXT, kind TEXT NOT NULL DEFAULT 'Personal goal',
        stage TEXT NOT NULL DEFAULT "Not started",
        timeframe TEXT NOT NULL DEFAULT 'No deadline',
        created TEXT NOT NULL, updated TEXT NOT NULL)""")
    # Keep older user databases compatible with the expanded quick-create form.
    project_columns = {row["name"] for row in con.execute("PRAGMA table_info(projects)").fetchall()}
    for column, declaration in (
        ("kind", "TEXT NOT NULL DEFAULT 'Personal goal'"),
        ("stage", "TEXT NOT NULL DEFAULT \"Not started\""),
        ("timeframe", "TEXT NOT NULL DEFAULT 'No deadline'"),
    ):
        if column not in project_columns:
            con.execute(f"ALTER TABLE projects ADD COLUMN {column} {declaration}")
    con.execute("""CREATE TABLE IF NOT EXISTS project_updates (
        id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL,
        note TEXT NOT NULL, created TEXT NOT NULL,
        FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE)""")
    con.commit()
    return con


def save_plan(path, task_id, plan):
    payload = json.dumps(plan, ensure_ascii=False)
    with closing(_connect(path)) as con, con:
        con.execute("""INSERT INTO task_plans(task_id, plan_json, updated) VALUES(?,?,?)
            ON CONFLICT(task_id) DO UPDATE SET plan_json=excluded.plan_json, updated=excluded.updated""",
            (int(task_id), payload, datetime.now().isoformat(timespec="seconds")))


def get_plan(path, task_id):
    with closing(_connect(path)) as con:
        row = con.execute("SELECT plan_json FROM task_plans WHERE task_id=?", (int(task_id),)).fetchone()
    return json.loads(row["plan_json"]) if row else None


def delete_plan(path, task_id):
    with closing(_connect(path)) as con, con:
        con.execute("DELETE FROM task_plans WHERE task_id=?", (int(task_id),))


def create_project(path, title, description="", target_date=None, kind="Personal goal",
                   stage="Not started", timeframe="No deadline"):
    now = datetime.now().isoformat(timespec="seconds")
    with closing(_connect(path)) as con, con:
        cur = con.execute("""INSERT INTO projects
            (title,description,target_date,kind,stage,timeframe,created,updated)
            VALUES(?,?,?,?,?,?,?,?)""",
            (title.strip(), description.strip(), target_date, kind, stage, timeframe, now, now))
        return cur.lastrowid


def list_projects(path, include_archived=False):
    with closing(_connect(path)) as con:
        sql = "SELECT * FROM projects"
        if not include_archived:
            sql += " WHERE status='active'"
        return [dict(row) for row in con.execute(sql + " ORDER BY updated DESC").fetchall()]


def add_project_update(path, project_id, note):
    now = datetime.now().isoformat(timespec="seconds")
    with closing(_connect(path)) as con, con:
        con.execute("INSERT INTO project_updates(project_id,note,created) VALUES(?,?,?)",
                    (int(project_id), note.strip(), now))
        con.execute("UPDATE projects SET updated=? WHERE id=?", (now, int(project_id)))


def project_updates(path, project_id):
    with closing(_connect(path)) as con:
        return [dict(row) for row in con.execute(
            "SELECT * FROM project_updates WHERE project_id=? ORDER BY created DESC", (int(project_id),)).fetchall()]


def set_project_status(path, project_id, status):
    if status not in {"active", "completed", "archived"}:
        raise ValueError("Invalid project status")
    with closing(_connect(path)) as con, con:
        con.execute("UPDATE projects SET status=?, updated=? WHERE id=?",
                    (status, datetime.now().isoformat(timespec="seconds"), int(project_id)))
