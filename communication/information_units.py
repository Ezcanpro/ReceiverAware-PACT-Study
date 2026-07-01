import re
from typing import Dict, List


def _compact(text: str, max_chars: int = 700) -> str:
    """Normalize whitespace and keep messages bounded for communication use."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _extract_line(label: str, text: str) -> str:
    pattern = rf"{re.escape(label)}\s*[:\-]\s*(.+)"
    match = re.search(pattern, text or "", flags=re.IGNORECASE)
    return _compact(match.group(1), 400) if match else ""


def extract_information_units(
    task: Dict,
    sender_output: str,
    global_state: Dict,
    history: List[Dict],
) -> Dict[str, str]:
    """
    Split task/state/history/sender output into reusable information units.

    Missing units are returned as empty strings so communication adapters can
    degrade gracefully across QA and future code-generation tasks.
    """
    question = task.get("raw_question") or task.get("question") or ""
    context = global_state.get("context_part", "")
    previous_messages = "\n".join(
        f"{msg.get('sender', 'Agent')}: {msg.get('message', '')}" for msg in history[-3:]
    )

    current_answer = _extract_line("Final Answer", sender_output)
    if not current_answer:
        current_answer = _extract_line("Answer", sender_output)
    sender_action = _extract_line("Action Required", sender_output) or _extract_line("ACTION", sender_output)
    sender_result = _extract_line("Action Result", sender_output) or _extract_line("RESULT", sender_output)
    environment_state = (
        _extract_line("Environment State", sender_output)
        or _extract_line("STATE", sender_output)
        or _compact(context, 500)
    )

    return {
        "task_prompt": _compact(question, 500),
        "task_title": _compact(task.get("title", ""), 200),
        "signature": _compact(task.get("signature", ""), 250),
        "requirements": _compact(task.get("requirements", question), 500),
        "input_output": _compact(task.get("input_output", ""), 400),
        "constraints": _compact(task.get("constraints", task.get("level", "")), 300),
        "algorithm_idea": _compact(_extract_line("Algorithm", sender_output), 400),
        "edge_cases": _compact(task.get("edge_cases", ""), 300),
        "current_code": _compact(task.get("current_code", global_state.get("current_code", "")), 800),
        "current_answer": _compact(current_answer, 300),
        "test_cases": _compact(global_state.get("test_cases", ""), 500),
        "test_result": _compact(global_state.get("test_result", ""), 500),
        "runtime_error": _compact(global_state.get("runtime_error", ""), 500),
        "review_issues": _compact(global_state.get("review_issues", ""), 500),
        "fix_suggestions": _compact(global_state.get("fix_suggestions", ""), 500),
        "sender_action": _compact(sender_action, 400),
        "sender_result": _compact(sender_result or current_answer or sender_output, 500),
        "previous_messages": _compact(previous_messages, 700),
        "tool_observation": _compact(global_state.get("tool_observation", ""), 500),
        "environment_state": _compact(environment_state, 700),
    }
