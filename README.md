# RESTART AI

RESTART AI is a task and project companion for people who want to make progress without maintaining a perfect productivity routine. It combines task recovery, editable planning, longer-running projects, personal activity history and RESTART GROVE.

## Run locally

Use Python 3.12 for the supplied model environment.

```powershell
py -3.12 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\\Scripts\\Activate.ps1
```

## Current features

- **Task recovery:** save unfinished tasks with category, blocker, available time, energy and an initial duration estimate.
- **Task brief:** record exact instructions, the definition of done, completed work and constraints.
- **Restart plan:** create a structured plan using transparent templates and blocker-specific rules.
- **Editable workspace:** edit step titles, descriptions and estimates; mark steps complete; add steps; reorder and save the plan.
- **Projects and goals:** group tasks under a longer-running project, set a target date, record progress notes and mark a project complete or active.
- **Restart recommendations:** use the included public-dataset model to estimate suitable weekday/weekend and time-of-day contexts.
- **RESTART GROVE:** keep a named companion and unlock garden details through comeback actions. Breaks do not remove progress.
- **Personal patterns:** review logged sessions and self-reported completion times.

## What the model does — and does not do

The saved scikit-learn model is trained on the MS-LaTTE dataset. It estimates time-context suitability patterns from task wording and category. It does not predict whether a person will complete a task, diagnose procrastination or generate the task plan.

Task breakdowns and blocker strategies are produced by editable, rule-based templates using the details entered by the user. Duration values are planning estimates or medians of at least three user-reported completed tasks in the same category. Personal task history is not used to train the public-dataset model.

## Data and privacy

The app currently stores projects, tasks, plans, sessions and companion progress in a local SQLite database (`tasks.db`). Existing databases are migrated when the app opens. Keep a backup of this file before replacing project files.

This build is intended for local development and testing. It is **not yet ready for a public multi-user deployment**: the database is local and there is no authentication or per-user cloud data isolation. Do not deploy it publicly with personal data until that architecture has been added.

## Tests

```powershell
python -m unittest discover -s tests -t .
```

## Project structure

```text
app.py
restart/
  data.py
  recommender.py
  storage.py
  task_planner.py
  plan_storage.py
models/
  restart_ai.joblib
  metrics.json
data/
  MS-LaTTE.json
assets/
  grove_companion.png
  moss_idle.gif
tests/
```


## Visual experience

The interface uses a soft botanical palette (warm cream, pastel sage, eucalyptus and forest green). Moss has a new 3D-style illustrated companion asset with gentle floating and greeting animations. Projects & Goals uses quick choices for project type, current stage and timeframe; longer descriptions and target dates are optional. Users can record progress with one-click check-ins or add a note when they want to.

The companion image is an original generated visual asset stored at `assets/moss_3d.png`.
