"""Loading, cleaning and labelling the MS-LaTTE dataset."""
import json
import re
from collections import Counter

import pandas as pd

DAY_TYPES = ("WD", "WE")
PARTS = ("morning", "afternoon", "evening", "night")
LABELS = [f"{d}-{p}" for d in DAY_TYPES for p in PARTS]
# A slot is a positive label when at least this many of the 5 annotators chose it.
MIN_VOTES = 2


def clean_text(text):
    """Lower-case, drop punctuation and digits (MS-LaTTE randomised numbers)."""
    text = re.sub(r"[^\w\s]|[\d_]", " ", str(text or "").lower())
    return " ".join(text.split())


def make_input(title, category=""):
    """One row of model input: task title and list title (category)."""
    return {"title": clean_text(title), "category": clean_text(category)}


def slots_of(judgement):
    """Expand one annotator's answer into slots; 'anytime' covers the whole day type."""
    slots = set()
    for label in str(judgement.get("Times") or "").split(","):
        day, _, part = label.strip().partition("-")
        if day in DAY_TYPES:
            if part == "anytime":
                slots.update(f"{day}-{p}" for p in PARTS)
            elif part in PARTS:
                slots.add(f"{day}-{part}")
    return slots


def load_dataset(path):
    """Return one row per unique (title, category) with 0/1 columns for LABELS."""
    with open(path, encoding="utf-8") as fh:
        records = json.load(fh)

    merged = {}
    for rec in records:
        row = make_input(rec.get("TaskTitle"), rec.get("ListTitle"))
        known = [j for j in rec.get("TimeJudgements", [])
                 if str(j.get("Known")).lower() == "yes"]
        if not row["title"] or not known:
            continue  # unusable: no text, or nobody understood the task
        entry = merged.setdefault((row["title"], row["category"]), [Counter(), 0])
        for judgement in known:
            entry[0].update(slots_of(judgement))
        entry[1] += 1  # number of records merged into this row

    rows = []
    for (title, category), (votes, n) in merged.items():
        row = {"title": title, "category": category}
        row.update({lab: int(votes[lab] >= MIN_VOTES * n) for lab in LABELS})
        if any(row[lab] for lab in LABELS):  # drop rows with no agreement at all
            rows.append(row)
    return pd.DataFrame(rows)
