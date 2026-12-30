"""Transparent task breakdown and restart-strategy helpers.

This module uses explicit user inputs and editable heuristics. It does not call
an LLM or claim that task duration is an ML prediction.
"""
from __future__ import annotations

import re
from typing import Dict, List


STRATEGIES = {
    "I'm not sure where to begin": {
        "name": "Find the first visible action",
        "why": "Uncertainty makes a task feel harder to enter. Start by locating the materials and identifying one concrete action.",
        "moves": ["Open the exact file, page, tool or place where the task lives.", "Read the brief and mark the first thing that needs a decision.", "Write one sentence describing the next physical action."],
        "first": "Spend five minutes opening the task and identifying its very next action.",
    },
    "It feels too big or overwhelming": {
        "name": "Shrink the task",
        "why": "A large outcome can hide several smaller decisions. Separate the first step from the whole project.",
        "moves": ["Choose one small section or outcome that can be handled independently.", "Set a short timer and work only on that section.", "Leave the rest of the task untouched until you decide what comes next."],
        "first": "Choose one tiny section and work on it for five minutes only.",
    },
    "I don't have enough time": {
        "name": "Use a small time window",
        "why": "A short session can still create a useful hand-off point for the next session.",
        "moves": ["Pick an action that fits the time available.", "Avoid starting a step that needs a long uninterrupted block.", "Before stopping, write a one-line note for your next session."],
        "first": "Do one self-contained action that fits into the next five to ten minutes.",
    },
    "I've lost motivation": {
        "name": "Start before you feel ready",
        "why": "Motivation can follow action. Make the first commitment small enough that you do not need to feel motivated first.",
        "moves": ["Prepare the workspace or materials without requiring yourself to finish anything.", "Try one short, low-pressure work interval.", "After the interval, choose freely whether to continue or stop."],
        "first": "Set a five-minute timer and begin with the easiest visible action.",
    },
    "I'm worried I won't do it well": {
        "name": "Separate creating from judging",
        "why": "Trying to produce a polished result immediately can make starting feel risky. Make a rough version first, then review it separately.",
        "moves": ["Write or create a deliberately rough first version.", "Do not edit while generating the first draft.", "Make a separate review list for a later session."],
        "first": "Create a rough, imperfect first version of one small part.",
    },
    "I got distracted by other things": {
        "name": "Reduce the number of open loops",
        "why": "A clear starting point and one reduced distraction can make it easier to re-enter the task.",
        "moves": ["Close or silence one likely distraction.", "Keep only the materials needed for this step visible.", "Write down unrelated thoughts so you can return to them later."],
        "first": "Put away one distraction, open the task and work for five minutes.",
    },
    "Something else / I'm not sure": {
        "name": "Reconnect without pressure",
        "why": "You do not need to identify the perfect reason before taking a small step.",
        "moves": ["Review what has already been done.", "Identify what is unclear or missing, if anything.", "Choose one action that would make the next session easier."],
        "first": "Spend five minutes reviewing where you left off and write down one next action.",
    },
}

TEMPLATES = {
    "writing": [
        ("Reconnect with the brief", "Read the instructions and highlight the required deliverables."),
        ("Build a simple structure", "Create headings or bullet points for the main sections."),
        ("Gather the material", "Collect the notes, references or examples needed for the first section."),
        ("Create a rough first draft", "Write one section without stopping to polish every sentence."),
        ("Review against the requirements", "Check the draft against the instructions and list what is still missing."),
    ],
    "study": [
        ("Choose a specific learning target", "Pick one topic, concept or set of questions rather than the whole subject."),
        ("Check what you already know", "Skim the notes and mark what feels familiar versus unclear."),
        ("Study one small section", "Work through one section and make a short summary in your own words."),
        ("Test your understanding", "Answer a few questions without looking at the notes."),
        ("Record the next gap", "Write down the one concept or question to revisit next time."),
    ],
    "project": [
        ("Reopen the current work", "Open the latest version and identify its current state."),
        ("Define the next deliverable", "Choose one small output that can be completed independently."),
        ("Prepare what you need", "Gather files, references, tools or feedback required for that output."),
        ("Make one working version", "Create or implement the smallest useful piece; keep it rough if needed."),
        ("Check and hand off", "Review the result and write the next action so restarting is easier."),
    ],
    "admin": [
        ("Locate the request or form", "Open the relevant website, message or document and check the latest requirements."),
        ("List the information needed", "Write down the details and documents you need before submitting."),
        ("Gather missing information", "Collect the required details and mark anything you still need to obtain."),
        ("Complete a first pass", "Fill in the straightforward sections without worrying about final submission yet."),
        ("Review and submit or schedule", "Check the details and decide whether to submit now or set a clear next action."),
    ],
    "home": [
        ("Choose one small zone", "Limit the task to one shelf, surface, drawer or small area."),
        ("Prepare what you need", "Get the bag, cloth, supplies or storage items ready."),
        ("Do one pass", "Sort, clean or organise only the chosen zone."),
        ("Put things back", "Return the items that belong and set aside anything needing a decision."),
        ("Choose the next zone", "Stop at a clear boundary and note the next small area, if needed."),
    ],
    "generic": [
        ("Reconnect with the outcome", "Describe what a finished result would look like in one sentence."),
        ("Identify the next dependency", "Work out what information, material or decision is needed first."),
        ("Prepare the starting point", "Open the relevant materials and remove one obstacle to beginning."),
        ("Make a small first version", "Complete one concrete piece of the task rather than the whole outcome."),
        ("Review and choose the next move", "Check what changed and write down the next action."),
    ],
}


def _kind(text: str, category: str) -> str:
    s = f"{text} {category}".lower()
    if re.search(r"essay|assignment|report|proposal|write|draft|article|research paper|presentation", s):
        return "writing"
    if re.search(r"study|revise|exam|learn|chapter|lecture|quiz|practice questions", s):
        return "study"
    if re.search(r"project|code|app|website|design|build|develop|campaign|portfolio", s):
        return "project"
    if re.search(r"form|apply|application|email|invoice|payment|register|book|renew|admin", s):
        return "admin"
    if re.search(r"clean|tidy|organis|declutter|laundry|dishes|room|house", s):
        return "home"
    return "generic"


def _instruction_lines(instructions: str) -> List[str]:
    lines = []
    for raw in (instructions or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", raw).strip()
        if line:
            lines.append(line)
    return lines[:12]


def build_plan(*, title: str, category: str = "Other", instructions: str = "",
               done_looks_like: str = "", already_done: str = "", constraints: str = "",
               blocker: str = "Something else / I'm not sure", total_minutes: int = 120,
               available_minutes: int = 15, detail: str = "Balanced") -> Dict:
    """Build a task-specific, editable plan and blocker-aware restart strategy."""
    title = (title or "Untitled task").strip()
    strategy = STRATEGIES.get(blocker, STRATEGIES["Something else / I'm not sure"])
    kind = _kind(title + " " + instructions, category)
    template = TEMPLATES[kind]
    if detail == "Quick" :
        template = [template[0], template[2], template[-1]]
    elif detail == "Detailed":
        template = template + [("Finalise the result", "Complete the remaining checks and save or submit the finished work.")]

    total = max(10, int(total_minutes))
    weights = [0.12, 0.16, 0.20, 0.32, 0.20] if len(template) == 5 else [0.2, 0.35, 0.45]
    if len(template) == 6:
        weights = [0.10, 0.12, 0.16, 0.28, 0.18, 0.16]
    durations = [max(5, round(total * w / 5) * 5) for w in weights]
    # Keep estimates plausible and make the total transparent rather than falsely precise.
    steps = []
    for i, ((name, action), mins) in enumerate(zip(template, durations), 1):
        steps.append({"number": i, "title": name, "action": action, "minutes": mins})

    explicit = _instruction_lines(instructions)
    if explicit:
        # User-provided requirements are preserved visibly, not silently rewritten.
        steps.insert(max(1, len(steps)-1), {
            "number": 0, "title": "Check the specific instructions",
            "action": "Work through these requirements as you complete the relevant steps: " + "; ".join(explicit[:6]),
            "minutes": 5,
        })
        for i, step in enumerate(steps, 1):
            step["number"] = i

    first_minutes = min(max(5, int(available_minutes)), 10 if blocker == "It feels too big or overwhelming" else 15)
    first_action = strategy["first"]
    if already_done.strip():
        first_action = f"Start from where you left off: {already_done.strip()[:240]}. Then {first_action[0].lower() + first_action[1:]}"
    if constraints.strip():
        constraint_note = constraints.strip()[:400]
    else:
        constraint_note = "No additional constraints provided."

    return {
        "title": title, "kind": kind, "steps": steps,
        "strategy": strategy, "first_action": first_action,
        "first_minutes": first_minutes, "total_estimate": sum(s["minutes"] for s in steps),
        "done_looks_like": done_looks_like.strip(), "already_done": already_done.strip(),
        "constraints": constraint_note, "instructions": explicit,
        "detail": detail,
        "note": "This is a structured starting plan based on your inputs and transparent templates. Time estimates are planning estimates, not a learned prediction.",
    }
