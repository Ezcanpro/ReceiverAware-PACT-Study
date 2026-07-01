import argparse
from typing import Dict, List

from models import ModelWrapper
from utils import extract_answer, exact_match, f1_score, normalize_answer, strip_think_tags


_PROVIDERS = {"openai", "api", "openai-compatible"}


def _system(method_name: str) -> str:
    return (
        f"You are running the {method_name} communication policy in a two-agent "
        "question-answering system. Return only the requested public message. "
        "Do not reveal private reasoning, analysis steps, or thinking process."
    )


def _policy_instruction(method_name: str, is_final_turn: bool) -> str:
    if method_name == "full_content":
        if is_final_turn:
            return """\
STRICT OUTPUT FORMAT:
Shared Content: [include all relevant local evidence and useful prior evidence]
Reasoned Answer: [brief public explanation based on shared evidence]
Final Answer: <answer>"""
        return """\
STRICT OUTPUT FORMAT:
Shared Content: [share all local evidence that may be useful, including the relevant sentence and any useful context]
Next Need: [what the other agent should verify or provide]"""

    if method_name == "brief_summary":
        if is_final_turn:
            return """\
STRICT OUTPUT FORMAT:
Brief Summary: [one short sentence with the key combined evidence]
Final Answer: <answer>"""
        return """\
STRICT OUTPUT FORMAT:
Brief Summary: [one short sentence with the key fact from your context]
Need: [one short sentence describing what the next agent should add]"""

    if method_name == "artifact_only":
        if is_final_turn:
            return """\
STRICT OUTPUT FORMAT:
Artifact: {"answer": "<short answer>", "support": "<minimal supporting entity or title>"}
Final Answer: <answer>"""
        return """\
STRICT OUTPUT FORMAT:
Artifact: {"entity": "<key entity or answer candidate>", "evidence_title": "<title only>"}"""

    raise ValueError(f"Unknown baseline method: {method_name}")


def _build_prompt(
    *,
    method_name: str,
    agent_id: str,
    raw_question: str,
    context_part: str,
    conversation_history: str,
    is_final_turn: bool,
) -> List[Dict]:
    partner = "B" if agent_id == "A" else "A"
    history_block = f"\n## Conversation so far:\n{conversation_history}\n" if conversation_history else ""
    user_content = f"""\
/no_think
You are Agent {agent_id} in a two-agent question-answering system.
You hold 5 context paragraphs. Agent {partner} holds 5 different paragraphs.
Use the {method_name} communication policy.

Rules:
- Do NOT write private reasoning, hidden analysis, or a thinking process.
- Start with the exact field name required by the output format.
- Follow the output format exactly.
- Use only information grounded in the provided context or prior public messages.

Question: {raw_question}

Your Context (Agent {agent_id}):
{context_part}
{history_block}
{_policy_instruction(method_name, is_final_turn)}

Agent {agent_id}:"""
    return [
        {"role": "system", "content": _system(method_name)},
        {"role": "user", "content": user_content},
    ]


class BaselineMethod:
    """
    API/HF-compatible baselines for the split-evidence HotpotQA setting.

    The interaction pattern matches PACT's alternating A/B turns. The only
    difference is the public communication policy: full_content,
    brief_summary, or artifact_only.
    """

    def __init__(
        self,
        model: ModelWrapper,
        method_name: str,
        *,
        max_new_tokens_each: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generate_bs: int = 1,
        max_turns: int = 4,
        args: argparse.Namespace = None,
    ) -> None:
        self.model = model
        self.method_name = method_name
        self.max_new_tokens_each = max_new_tokens_each
        self.temperature = temperature
        self.top_p = top_p
        self.generate_bs = max(1, generate_bs)
        self.max_turns = max_turns
        self.args = args
        if method_name not in {"full_content", "brief_summary", "artifact_only"}:
            raise ValueError(f"Unsupported baseline method: {method_name}")

    def _generate(self, batch_messages, input_ids, attention_mask, max_new_tokens=None) -> List[str]:
        n = max_new_tokens or self.max_new_tokens_each
        if getattr(self.model, "model_provider", "") in _PROVIDERS:
            return self.model.openai_generate_text_batch(
                batch_messages,
                max_new_tokens=n,
                temperature=self.temperature,
                top_p=self.top_p,
            )
        if self.model.use_vllm:
            prompts = [self.model.render_chat(m, add_generation_prompt=True) for m in batch_messages]
            return self.model.vllm_generate_text_batch(
                prompts,
                max_new_tokens=n,
                temperature=self.temperature,
                top_p=self.top_p,
            )
        return self.model.generate_text_batch(
            input_ids,
            attention_mask,
            max_new_tokens=n,
            temperature=self.temperature,
            top_p=self.top_p,
        )

    def run_batch(self, items: List[Dict]) -> List[Dict]:
        if len(items) > self.generate_bs:
            raise ValueError("Batch size exceeds configured generate_bs")

        batch_size = len(items)
        histories = [""] * batch_size
        comm_tokens = [0] * batch_size
        agent_traces: List[List[Dict]] = [[] for _ in range(batch_size)]
        last_outputs = [""] * batch_size

        for turn in range(self.max_turns):
            agent_id = "A" if turn % 2 == 0 else "B"
            ctx_key = "context_a55" if agent_id == "A" else "context_b55"
            is_final = (turn == self.max_turns - 1)

            msgs = [
                _build_prompt(
                    method_name=self.method_name,
                    agent_id=agent_id,
                    raw_question=items[idx]["raw_question"],
                    context_part=items[idx][ctx_key],
                    conversation_history=histories[idx],
                    is_final_turn=is_final,
                )
                for idx in range(batch_size)
            ]

            prompts, ids, mask, tokens_batch = self.model.prepare_chat_batch(
                msgs, add_generation_prompt=True
            )
            outputs = self._generate(msgs, ids, mask, max_new_tokens=self.max_new_tokens_each)

            for idx in range(batch_size):
                text = outputs[idx].strip()
                comm_tokens[idx] += self.model.count_tokens(text)
                clean = strip_think_tags(text)
                histories[idx] += f"\nAgent {agent_id}: {clean}\n"
                if is_final:
                    last_outputs[idx] = text

                agent_traces[idx].append({
                    "name": f"Agent {agent_id}",
                    "role": f"{self.method_name}_{agent_id.lower()}_turn{turn}",
                    "turn": turn,
                    "is_final": is_final,
                    "input": prompts[idx],
                    "input_ids": [] if ids is None else ids[idx][mask[idx].bool()].cpu().tolist(),
                    "input_tokens": tokens_batch[idx],
                    "output": text,
                    "output_tokens": self.model.count_tokens(text),
                })

        results: List[Dict] = []
        for idx, item in enumerate(items):
            raw_output = last_outputs[idx]
            pred = extract_answer(raw_output)
            gold = item["gold"]
            total_tokens = sum(
                len(a.get("input_tokens", [])) + a.get("output_tokens", 0)
                for a in agent_traces[idx]
            )
            results.append({
                "id": item.get("id", ""),
                "question": item["raw_question"],
                "gold": gold,
                "solution": item["solution"],
                "prediction": normalize_answer(pred),
                "raw_prediction": raw_output,
                "agents": agent_traces[idx],
                "correct": exact_match(pred, gold),
                "f1": f1_score(pred, gold),
                "communication_tokens": comm_tokens[idx],
                "total_tokens": total_tokens,
                "type": item.get("type", ""),
                "level": item.get("level", ""),
                "method": self.method_name,
            })
        return results

    def run_item(self, item: Dict) -> Dict:
        return self.run_batch([item])[0]
