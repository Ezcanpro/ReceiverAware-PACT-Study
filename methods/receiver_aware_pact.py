import argparse
from typing import Dict, List

from communication.receiver_aware_pact import (
    build_receiver_aware_pact_message,
    load_receiver_profiles,
)
from models import ModelWrapper
from utils import extract_answer, exact_match, f1_score, normalize_answer, strip_think_tags


_PROVIDERS = {"openai", "api", "openai-compatible"}


def _system() -> str:
    return (
        "You are a sender agent in a multi-agent QA system. Produce compact, "
        "grounded public content for the receiver. Do not reveal chain-of-thought."
    )


def _receiver_for_turn(turn: int, max_turns: int) -> str:
    return "Final" if turn == max_turns - 1 else "EvidenceAgent"


def _build_raw_sender_prompt(
    *,
    agent_id: str,
    receiver_agent: str,
    raw_question: str,
    context_part: str,
    conversation_history: str,
    is_final_turn: bool,
) -> List[Dict]:
    partner = "B" if agent_id == "A" else "A"
    history_block = f"\n## Receiver-aware public history:\n{conversation_history}\n" if conversation_history else ""
    final_line = "Also include Final Answer: <answer>." if is_final_turn else "Do not output a final answer yet."
    user_content = f"""\
/no_think
You are Agent {agent_id}. The receiver is {receiver_agent} ({partner if receiver_agent != 'Final' else 'final solver'}).
Use your local context and prior public messages to produce a compact raw sender output.

Rules:
- Do NOT reveal private reasoning or step-by-step analysis.
- Ground every claim in your context or prior public messages.
- Include only facts that are useful for the receiver role.
- {final_line}

Question: {raw_question}

Your Context (Agent {agent_id}):
{context_part}
{history_block}
STRICT OUTPUT FORMAT:
Action Required: [one receiver-specific action]
Environment State: [one or two key grounded facts]
Action Result: [reusable result for the receiver]
{"Final Answer: <answer>" if is_final_turn else ""}

Agent {agent_id}:"""
    return [
        {"role": "system", "content": _system()},
        {"role": "user", "content": user_content},
    ]


class ReceiverAwarePACTMethod:
    """
    Receiver-aware PACT for split-evidence HotpotQA.

    It keeps ACTION / STATE / RESULT but conditions the public handoff on a
    receiver role profile and a granularity controller. In this QA setting,
    intermediate turns target an EvidenceAgent, while the final turn targets
    the Final receiver.
    """

    def __init__(
        self,
        model: ModelWrapper,
        *,
        max_new_tokens_each: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generate_bs: int = 1,
        max_turns: int = 4,
        args: argparse.Namespace = None,
        receiver_profiles_path: str = "configs/receiver_profiles.json",
    ) -> None:
        self.model = model
        self.max_new_tokens_each = max_new_tokens_each
        self.temperature = temperature
        self.top_p = top_p
        self.generate_bs = max(1, generate_bs)
        self.max_turns = max_turns
        self.args = args
        self.receiver_profiles = load_receiver_profiles(receiver_profiles_path)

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
        structured_histories: List[List[Dict]] = [[] for _ in range(batch_size)]
        comm_tokens = [0] * batch_size
        agent_traces: List[List[Dict]] = [[] for _ in range(batch_size)]
        last_outputs = [""] * batch_size
        metadata_by_sample: List[List[Dict]] = [[] for _ in range(batch_size)]

        for turn in range(self.max_turns):
            agent_id = "A" if turn % 2 == 0 else "B"
            ctx_key = "context_a55" if agent_id == "A" else "context_b55"
            is_final = (turn == self.max_turns - 1)
            receiver_agent = _receiver_for_turn(turn, self.max_turns)

            msgs = [
                _build_raw_sender_prompt(
                    agent_id=agent_id,
                    receiver_agent=receiver_agent,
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
            raw_outputs = self._generate(msgs, ids, mask, max_new_tokens=self.max_new_tokens_each)

            for idx in range(batch_size):
                raw_text = raw_outputs[idx].strip()
                clean_raw = strip_think_tags(raw_text)
                global_state = {
                    "context_part": items[idx][ctx_key],
                    "success": None,
                    "level": items[idx].get("level", ""),
                }
                public_message = build_receiver_aware_pact_message(
                    task=items[idx],
                    sender_agent=f"Agent {agent_id}",
                    receiver_agent=receiver_agent,
                    sender_output=clean_raw,
                    global_state=global_state,
                    history=structured_histories[idx],
                    receiver_profiles=self.receiver_profiles,
                )
                metadata = global_state.get("_receiver_aware_metadata", [])[-1]
                metadata_by_sample[idx].append({
                    "turn": turn,
                    "sender": f"Agent {agent_id}",
                    **metadata,
                    "message": public_message,
                })

                comm_tokens[idx] += self.model.count_tokens(public_message)
                histories[idx] += f"\nAgent {agent_id} to {receiver_agent}: {public_message}\n"
                structured_histories[idx].append({
                    "sender": f"Agent {agent_id}",
                    "receiver": receiver_agent,
                    "message": public_message,
                })

                if is_final:
                    last_outputs[idx] = public_message

                agent_traces[idx].append({
                    "name": f"Agent {agent_id}",
                    "role": f"receiver_aware_pact_{agent_id.lower()}_turn{turn}_to_{receiver_agent.lower()}",
                    "turn": turn,
                    "receiver_agent": receiver_agent,
                    "is_final": is_final,
                    "input": prompts[idx],
                    "input_ids": [] if ids is None else ids[idx][mask[idx].bool()].cpu().tolist(),
                    "input_tokens": tokens_batch[idx],
                    "raw_sender_output": raw_text,
                    "output": public_message,
                    "output_tokens": self.model.count_tokens(public_message),
                    "selected_information_units": metadata.get("selected_information_units", []),
                    "receiver_specificity_score": metadata.get("receiver_specificity_score", 0.0),
                    "granularity": metadata.get("granularity", ""),
                })

        results: List[Dict] = []
        for idx, item in enumerate(items):
            raw_output = last_outputs[idx]
            pred = extract_answer(raw_output)
            gold = item["gold"]
            total_tokens = sum(
                len(a.get("input_tokens", [])) + self.model.count_tokens(a.get("raw_sender_output", ""))
                for a in agent_traces[idx]
            )
            avg_specificity = (
                sum(a.get("receiver_specificity_score", 0.0) for a in agent_traces[idx])
                / max(len(agent_traces[idx]), 1)
            )
            results.append({
                "id": item.get("id", ""),
                "question": item["raw_question"],
                "gold": gold,
                "solution": item["solution"],
                "prediction": normalize_answer(pred),
                "raw_prediction": raw_output,
                "agents": agent_traces[idx],
                "receiver_aware_messages": metadata_by_sample[idx],
                "correct": exact_match(pred, gold),
                "f1": f1_score(pred, gold),
                "communication_tokens": comm_tokens[idx],
                "total_tokens": total_tokens,
                "avg_receiver_specificity_score": round(avg_specificity, 4),
                "type": item.get("type", ""),
                "level": item.get("level", ""),
            })
        return results

    def run_item(self, item: Dict) -> Dict:
        return self.run_batch([item])[0]
