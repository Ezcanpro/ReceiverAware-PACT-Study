import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from communication.granularity import choose_granularity, resolve_profile
from communication.information_units import extract_information_units


def load_receiver_profiles(path: str = "configs/receiver_profiles.json") -> Dict:
    """Load receiver profiles from JSON with a clear error if the file is absent."""
    profile_path = Path(path)
    if not profile_path.exists():
        raise FileNotFoundError(f"Receiver profile config not found: {profile_path}")
    return json.loads(profile_path.read_text(encoding="utf-8"))


def _select_units(units: Dict[str, str], needs: List[str], granularity: str) -> List[Tuple[str, str]]:
    if granularity == "low":
        priority = {"sender_action", "sender_result", "current_answer", "task_prompt"}
        return [(name, units.get(name, "")) for name in needs if name in priority and units.get(name, "")][:2]

    if granularity == "medium":
        priority = ["sender_action", "environment_state", "sender_result", "current_answer"]
        return [(name, units.get(name, "")) for name in priority if name in needs and units.get(name, "")][:3]

    priority = [
        "sender_action",
        "environment_state",
        "sender_result",
        "current_answer",
        "runtime_error",
        "test_result",
        "review_issues",
        "fix_suggestions",
    ]
    selected = [(name, units.get(name, "")) for name in priority if name in needs and units.get(name, "")]
    if not selected:
        selected = [(name, units.get(name, "")) for name in needs if units.get(name, "")][:4]
    return selected[:5]


def _state_text(selected_units: List[Tuple[str, str]], preferred_format: str) -> str:
    if not selected_units:
        return "No receiver-specific state was available."
    labels = {
        "task_prompt": "Task",
        "environment_state": "Evidence",
        "sender_result": "Result",
        "sender_action": "Need",
        "current_answer": "Answer",
        "runtime_error": "Error",
        "test_result": "Tests",
        "review_issues": "Issues",
        "fix_suggestions": "Fix",
    }
    return "; ".join(f"{labels.get(name, name)}: {value}" for name, value in selected_units)


def build_receiver_aware_pact_message(
    task: dict,
    sender_agent: str,
    receiver_agent: str,
    sender_output: str,
    global_state: dict,
    history: list,
    receiver_profiles: dict,
    granularity: Optional[str] = None,
) -> str:
    """
    Build ACTION / STATE / RESULT conditioned on the receiver profile.

    The adapter selects only information units requested by the receiver role
    and adjusts detail using the granularity controller. It never forwards full
    private reasoning or full history unless high granularity selects a compact
    recent-history unit.
    """
    profile = resolve_profile(receiver_agent, receiver_profiles)
    if not profile:
        profile = {
            "goal": f"continue the task as {receiver_agent}",
            "needs": ["task_prompt", "environment_state", "sender_result"],
            "preferred_format": "compact structured handoff",
            "default_granularity": "medium",
        }

    chosen_granularity = choose_granularity(
        receiver_agent,
        global_state,
        receiver_profiles,
        requested=granularity,
    )
    units = extract_information_units(task, sender_output, global_state, history)
    needs = profile.get("needs", [])
    selected_units = _select_units(units, needs, chosen_granularity)
    selected_names = [name for name, _ in selected_units]
    specificity = (len(set(selected_names) & set(needs)) / len(needs)) if needs else 0.0

    if receiver_agent in {"Final", "Solver", "Refiner"}:
        action = "Produce the final answer from the selected evidence."
    elif receiver_agent == "EvidenceAgent":
        action = "Combine this evidence with your local context."
    else:
        action = profile.get("goal", "continue the task")
    state = _state_text(selected_units, profile.get("preferred_format", "structured handoff"))
    result = units.get("sender_result") or units.get("current_answer") or "No reusable result was produced."

    message = (
        f"ACTION: {action}\n"
        f"STATE: {state}\n"
        f"RESULT: {result}"
    )
    if receiver_agent in {"Final", "Solver", "Refiner"} and units.get("current_answer"):
        message += f"\nFinal Answer: {units['current_answer']}"

    metadata = {
        "receiver_agent": receiver_agent,
        "granularity": chosen_granularity,
        "selected_information_units": selected_names,
        "receiver_specificity_score": round(specificity, 4),
    }
    global_state.setdefault("_receiver_aware_metadata", []).append(metadata)
    return message
