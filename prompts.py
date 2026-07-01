"""
Prompt builder for the PACT split-evidence interaction setting.

The prompt instructs each agent to communicate only an action-state record
(ACTION / STATE / RESULT) and to keep any private reasoning out of the
public message. It follows the Qwen chat-template convention but works with
any model that has a chat template registered in its tokenizer.
"""

from typing import List, Dict


def _system() -> str:
    return (
        "You are a multi-agent communication module. "
        "Return only the required public protocol fields. "
        "Never reveal private reasoning, analysis, steps, or thinking process."
    )


def build_prompt_pact(
    agent_id: str,
    raw_question: str,
    context_part: str,
    conversation_history: str,
    is_first_turn: bool,
    is_final_turn: bool,
) -> List[Dict]:
    """
    Build the prompt for one PACT agent turn in the split-evidence setting.

    Each public message must follow the action-state format:
        Action Required  (ACTION) -- what fact is provided or requested
        Environment State (STATE) -- the grounding evidence sentence
        Action Result    (RESULT) -- the direct factual contribution
    No chain-of-thought is emitted in the public message; the model may still
    reason privately inside <think>...</think>, which is stripped from the
    shared history before the message is passed to the next agent.
    The final turn additionally outputs: Final Answer: <answer>
    """
    partner = "B" if agent_id == "A" else "A"

    if is_final_turn:
        format_instruction = """\
STRICT OUTPUT FORMAT for this FINAL turn:
Action Required: [what fact was needed to answer]
Environment State: [the single key verbatim sentence that determines the answer]
Action Result: [the answer derived from combining both agents' evidence]
Final Answer: <your answer>"""
    else:
        format_instruction = """\
STRICT OUTPUT FORMAT -- follow exactly, no chain-of-thought:
Action Required: [one sentence -- what fact you are providing or requesting]
Environment State: [verbatim sentence from your context most relevant to the question]
Action Result: [one sentence -- direct factual contribution, no reasoning]"""

    history_block = f"\n## Conversation so far:\n{conversation_history}\n" if conversation_history else ""

    user_content = f"""\
You are Agent {agent_id} in a two-agent question-answering system.
You hold 5 context paragraphs (1 relevant, 4 distractors). Agent {partner} holds 5 different paragraphs.
You must exchange structured messages with Agent {partner} to answer the question.

    Rules:
- /no_think
- Do NOT write reasoning, explanations, or "I think".
- Do NOT write phrases such as "thinking process", "analyze", "step", or "let's".
- Every message must follow the exact format below.
- Each field is exactly one sentence.
- Start your response with "Action Required:" and output nothing before it.

Question: {raw_question}

Your Context (Agent {agent_id}):
{context_part}
{history_block}
{format_instruction}

Agent {agent_id}:"""

    return [
        {"role": "system", "content": _system()},
        {"role": "user", "content": user_content},
    ]
