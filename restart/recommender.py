
"""RESTART AI — Hybrid Intelligence and Recommendation Engine.

Combines:
1. Trained ML time-slot prediction.
2. Explainable task classification.
3. Adaptive task decomposition.
4. Procrastination barrier estimation.
5. Personalised restart strategies.

No external API or LLM required.
"""

import re
from pathlib import Path
from datetime import datetime, timedelta

import joblib
import pandas as pd

from .data import make_input


HOURS = {
    "morning": (6, 12),
    "afternoon": (12, 17),
    "evening": (17, 21),
    "night": (21, 24),
}

CATEGORY_ALIASES = {
    "university": "school",
    "personal": "to do",
}

# Task classification patterns and recommended first actions.
TASK_TYPES = {
    "academic": {
        "pattern": r"study|exam|revise|revision|read|learn|chapter|course|lecture|quiz|homework",
        "steps": [
            "Open your notes and choose one small topic.",
            "Review the key concepts for that topic.",
            "Recall three important points without looking.",
            "Complete one practice question.",
            "Record what to study next.",
        ],
        "strategy": "Active Recall",
        "description": "Break learning into small sections and use retrieval practice."
    },
    "writing": {
        "pattern": r"assignment|essay|report|thesis|coursework|proposal|dissertation|write|draft",
        "steps": [
            "Open the document and read the instructions.",
            "Write a rough outline with three main points.",
            "Draft the easiest section first.",
            "Add supporting information.",
            "Review and improve the draft.",
        ],
        "strategy": "Ugly First Draft",
        "description": "Remove perfectionism by separating drafting from editing."
    },
    "communication": {
        "pattern": r"email|reply|call|phone|message|text|contact|follow up",
        "steps": [
            "Find the person you need to contact.",
            "Write down the purpose of the communication.",
            "Draft a short message.",
            "Review it once.",
            "Send or schedule the message.",
        ],
        "strategy": "Two-Minute Communication",
        "description": "Reduce the emotional effort of starting communication."
    },
    "organisation": {
        "pattern": r"clean|tidy|organize|organise|declutter|laundry|wash|vacuum|dishes|closet",
        "steps": [
            "Choose one small area.",
            "Remove items that do not belong there.",
            "Organise the remaining items.",
            "Clean the cleared area.",
            "Stop and review your progress.",
        ],
        "strategy": "One-Zone Method",
        "description": "Focus on one physical area instead of the entire environment."
    },
    "administrative": {
        "pattern": r"pay|bill|tax|bank|budget|invoice|form|apply|application|renew|register|book|purchase",
        "steps": [
            "Open the relevant website or document.",
            "Identify the information required.",
            "Collect the necessary details.",
            "Complete the easiest section.",
            "Review and submit when ready.",
        ],
        "strategy": "Friction Reduction",
        "description": "Make administrative tasks easier by preparing everything first."
    },
    "fitness": {
        "pattern": r"exercise|gym|run|walk|workout|yoga|fitness",
        "steps": [
            "Prepare your clothes and equipment.",
            "Move to your workout space.",
            "Begin with a gentle warm-up.",
            "Complete one manageable activity.",
            "Record your progress.",
        ],
        "strategy": "Minimum Viable Workout",
        "description": "Prioritise starting over completing an ambitious workout."
    },
    "technical": {
        "pattern": r"code|program|debug|project|app|website|design|presentation|slides|develop",
        "steps": [
            "Open the project and review its current state.",
            "Identify one specific problem or improvement.",
            "Break that improvement into a small change.",
            "Implement and test the change.",
            "Record the next development step.",
        ],
        "strategy": "Incremental Progress",
        "description": "Use small working improvements rather than attempting the entire project."
    },
}

DEFAULT_STEPS = [
    "Define what completing the task means.",
    "Identify the smallest possible first action.",
    "Prepare the materials you need.",
    "Work on the first action.",
    "Record the next step.",
]


def load_model(path=None):
    """Load the trained model using paths relative to the project root."""
    root = Path(__file__).resolve().parent.parent

    candidates = [
        Path(path) if path else None,
        root / "models" / "restart_ai.joblib",
        root / "models" / "restart_ai.job",
    ]

    for candidate in candidates:
        if candidate and candidate.exists():
            return joblib.load(candidate)

    raise FileNotFoundError(
        "Trained RESTART AI model not found in the models directory."
    )


def classify_task(title, category=""):
    """Classify a task using explainable text-pattern analysis."""
    text = f"{title} {category}".lower()

    for task_type, info in TASK_TYPES.items():
        if re.search(info["pattern"], text):
            return task_type, info

    return "general", {
        "steps": DEFAULT_STEPS,
        "strategy": "Smallest Next Action",
        "description": "Reduce the task to one achievable action."
    }


def estimate_barrier(
    title,
    days_postponed=0,
    available_minutes=30,
    obstacle="",
    energy="normal",
    previous_attempts=0,
):
    """Estimate the most likely starting barrier from available signals.

    This is an explainable heuristic estimate, not a clinical diagnosis.
    """

    obstacle = str(obstacle).lower()
    text = f"{title} {obstacle}".lower()

    if any(word in text for word in [
        "overwhelmed", "too much", "big task", "confused", "don't know where"
    ]):
        return {
            "barrier": "Overwhelm",
            "reason": "The task may feel too large or unclear.",
            "intervention": "Reduce the task to one tiny action."
        }

    if any(word in text for word in [
        "afraid", "scared", "failure", "perfect", "mistake", "anxious"
    ]):
        return {
            "barrier": "Fear of failure or perfectionism",
            "reason": "Fear of making mistakes may be making it harder to begin.",
            "intervention": "Create an imperfect first attempt without judging it."
        }

    if energy.lower() in ("low", "exhausted", "tired"):
        return {
            "barrier": "Low energy",
            "reason": "Your reported energy level may make a demanding session difficult.",
            "intervention": "Choose a low-effort action and a short session."
        }

    if available_minutes < 10:
        return {
            "barrier": "Limited time",
            "reason": "Your available time is limited.",
            "intervention": "Use a five-minute starting session."
        }

    if previous_attempts >= 2:
        return {
            "barrier": "Repeated difficulty starting",
            "reason": "Previous attempts suggest the current approach may not be working.",
            "intervention": "Change the approach and reduce the starting commitment."
        }

    if days_postponed >= 7:
        return {
            "barrier": "Prolonged avoidance",
            "reason": "The task has been postponed for at least a week.",
            "intervention": "Restart with a very small, five-minute action."
        }

    if days_postponed >= 3:
        return {
            "barrier": "Starting resistance",
            "reason": "Repeated postponement may indicate difficulty initiating the task.",
            "intervention": "Use a short ten-minute commitment."
        }

    return {
        "barrier": "Unidentified starting friction",
        "reason": "There is not enough information to identify a specific barrier.",
        "intervention": "Start with one clearly defined action."
    }


def generate_breakdown(title, category=""):
    """Generate an actionable task plan."""
    task_type, info = classify_task(title, category)

    return {
        "task_type": task_type,
        "steps": info["steps"].copy(),
        "strategy": info["strategy"],
        "description": info["description"],
    }


def predict(bundle, title, category=""):
    """Predict suitable time slots using the trained ML pipeline."""
    category = CATEGORY_ALIASES.get(
        category.strip().lower(), category
    )

    row = pd.DataFrame([make_input(title, category)])
    model = bundle["model"]

    vocabulary = (
        model.named_steps["features"]
        .named_transformers_["words"]
    )

    recognised = vocabulary.transform(row["title"]).nnz > 0

    probabilities = model.predict_proba(row)[0]

    return (
        dict(zip(bundle["labels"], map(float, probabilities))),
        recognised
    )


def suitable_slots(bundle, proba):
    good = [
        label
        for label, threshold in zip(
            bundle["labels"], bundle["thresholds"]
        )
        if proba[label] >= threshold
    ]

    return good or [max(proba, key=proba.get)]


def next_opportunity(bundle, proba, now, minutes):
    """Find the next suitable predicted time window."""
    good = suitable_slots(bundle, proba)
    best = max(proba[slot] for slot in good)

    strong = {
        slot for slot in good
        if proba[slot] >= 0.75 * best
    }

    for offset in range(8):
        day = now + timedelta(days=offset)
        day_type = "WE" if day.weekday() >= 5 else "WD"

        for part, (start, end) in HOURS.items():
            slot = f"{day_type}-{part}"

            midnight = day.replace(
                hour=0, minute=0, second=0, microsecond=0
            )

            begins = max(now, midnight + timedelta(hours=start))

            if (
                slot in strong
                and begins + timedelta(minutes=minutes)
                <= midnight + timedelta(hours=end)
            ):
                return slot, begins

    return None, None


def session_minutes(available, days_postponed):
    cap = (
        5 if days_postponed >= 7
        else 10 if days_postponed >= 3
        else 25
    )

    return max(1, min(int(available), cap))


def first_action(title, category=""):
    task_type, info = classify_task(title, category)

    step = info["steps"][0]

    if task_type == "writing":
        approach = "Draft badly first. Editing is a separate session."
    elif task_type == "academic":
        approach = "Use active recall and focus on one section at a time."
    else:
        approach = info["description"]

    return step, approach


def describe_time(begins, now):
    if begins - now < timedelta(minutes=1):
        return "now"

    days = (begins.date() - now.date()).days

    day = (
        "today" if days == 0
        else "tomorrow" if days == 1
        else begins.strftime("%A")
    )

    return f"{day} from {begins:%H:%M}"


def recommend(
    bundle,
    title,
    category="",
    days_postponed=0,
    available_minutes=30,
    now=None,
    obstacle="",
    energy="normal",
    previous_attempts=0,
):
    """Generate a complete hybrid-intelligence recommendation."""

    now = now or datetime.now()

    # Machine-learning prediction.
    probabilities, recognised = predict(bundle, title, category)

    # Adaptive session length.
    minutes = session_minutes(
        available_minutes, days_postponed
    )

    # Predicted productivity window.
    slot, begins = next_opportunity(
        bundle, probabilities, now, minutes
    )

    # Explainable task classification.
    breakdown = generate_breakdown(title, category)

    # Personalised barrier estimation.
    barrier = estimate_barrier(
        title,
        days_postponed,
        available_minutes,
        obstacle,
        energy,
        previous_attempts,
    )

    # First action and strategy.
    step, approach = first_action(title, category)

    return {
        # Existing application compatibility.
        "probabilities": probabilities,
        "suitable": suitable_slots(bundle, probabilities),
        "recognised": recognised,
        "slot": slot,
        "when": (
            describe_time(begins, now)
            if begins else "your next free moment"
        ),
        "minutes": minutes,
        "action": (
            f"{step} Work on it for {minutes} "
            f"minute{'s' if minutes != 1 else ''}."
        ),
        "approach": approach,

        # New hybrid intelligence outputs.
        "task_type": breakdown["task_type"],
        "steps": breakdown["steps"],
        "strategy": breakdown["strategy"],
        "strategy_description": breakdown["description"],
        "barrier": barrier["barrier"],
        "barrier_reason": barrier["reason"],
        "intervention": barrier["intervention"],

        # Explainability.
        "time_prediction_confidence": max(probabilities.values()),
        "ml_recognised": recognised,
        "intelligence_summary": (
            f"Task classified as {breakdown['task_type']}. "
            f"Potential barrier: {barrier['barrier']}. "
            f"Recommended approach: {breakdown['strategy']}."
        ),
    }


def slot_name(slot):
    day, part = slot.split("-")
    return f"{'Weekend' if day == 'WE' else 'Weekday'} {part}"
