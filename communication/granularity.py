from typing import Dict, Optional


def resolve_profile(receiver_agent: str, receiver_profiles: Dict) -> Dict:
    """Return a receiver profile, following simple alias mappings when present."""
    profile = receiver_profiles.get(receiver_agent, {})
    alias = profile.get("alias_for")
    if alias:
        return receiver_profiles.get(alias, {})
    return profile


def choose_granularity(
    receiver_agent: str,
    task_state: Dict,
    receiver_profiles: Dict,
    requested: Optional[str] = None,
) -> str:
    """
    Choose communication granularity from receiver role and execution state.

    low: ACTION + key RESULT
    medium: ACTION + core STATE + RESULT
    high: ACTION + detailed STATE + errors/fixes/history + RESULT
    """
    if requested in {"low", "medium", "high"}:
        return requested

    if task_state.get("runtime_error") or task_state.get("tests_failed") or task_state.get("success") is False:
        return "high"

    if receiver_agent in {"Reviewer", "Critic", "Final", "Solver", "Refiner"}:
        return "high"
    if receiver_agent in {"Tester", "EvidenceAgent"}:
        return "medium"

    profile = resolve_profile(receiver_agent, receiver_profiles)
    return profile.get("default_granularity", "medium")
