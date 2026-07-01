import argparse
from typing import Dict, List

from models import ModelWrapper
from prompts import build_prompt_pact
from utils import extract_answer, exact_match, f1_score, normalize_answer, strip_think_tags


class PACTMethod:
    """
    PACT (Protocolized Action-state Communication and Transmission) for the
    two-agent split-evidence interaction setting (Setting A).

    Two symmetric agents each hold 5 of the 10 context paragraphs (1 gold +
    4 distractors), so neither can answer alone. They exchange messages over
    `max_turns` alternating turns (A, B, A, B, ...) and the final turn
    produces the answer.

    PACT projects each agent's raw output into a compact public action-state
    message before it enters the shared history:
      - the agent may reason privately inside <think>...</think>;
      - only the structured action-state record (Action Required /
        Environment State / Action Result, i.e. ACTION / STATE / RESULT)
        survives into the shared history -- the private reasoning trace is
        stripped (`strip_think_tags`) and never re-read by later agents.

    Communication tokens are counted from the raw output (including <think>)
    so the metric stays consistent regardless of what is forwarded; the token
    savings come from the shrunken inputs of downstream turns.
    """

    def __init__(
        self,
        model: ModelWrapper,
        *,
        max_new_tokens_each: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        generate_bs: int = 1,
        max_turns: int = 4,
        args: argparse.Namespace = None,
    ) -> None:
        self.model = model
        self.max_new_tokens_each = max_new_tokens_each
        self.temperature = temperature
        self.top_p = top_p
        self.generate_bs = max(1, generate_bs)
        self.max_turns = max_turns
        self.args = args

    def _generate(self, batch_messages, input_ids, attention_mask, max_new_tokens=None) -> List[str]:
        n = max_new_tokens or self.max_new_tokens_each
        if getattr(self.model, "model_provider", "") in {"openai", "api", "openai-compatible"}:
            return self.model.openai_generate_text_batch(
                batch_messages,
                max_new_tokens=n,
                temperature=self.temperature,
                top_p=self.top_p,
            )
        if self.model.use_vllm:
            prompts = [self.model.render_chat(m, add_generation_prompt=True) for m in batch_messages]
            return self.model.vllm_generate_text_batch(prompts, max_new_tokens=n,
                                                        temperature=self.temperature, top_p=self.top_p)
        return self.model.generate_text_batch(input_ids, attention_mask, max_new_tokens=n,
                                              temperature=self.temperature, top_p=self.top_p)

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
            is_first = (turn == 0)
            is_final = (turn == self.max_turns - 1)

            msgs = [
                build_prompt_pact(
                    agent_id=agent_id,
                    raw_question=items[idx]["raw_question"],
                    context_part=items[idx][ctx_key],
                    conversation_history=histories[idx],
                    is_first_turn=is_first,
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
                # comm tokens counted from raw output (consistent metric)
                comm_tokens[idx] += self.model.count_tokens(text)

                # PACT projection: only the action-state record (think stripped)
                # enters the shared history seen by the next agent.
                clean = strip_think_tags(text)
                histories[idx] += f"\nAgent {agent_id}: {clean}\n"

                if is_final:
                    last_outputs[idx] = text

                agent_traces[idx].append({
                    "name": f"Agent {agent_id}",
                    "role": f"pact_{agent_id.lower()}_turn{turn}",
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
            })
        return results

    def run_item(self, item: Dict) -> Dict:
        return self.run_batch([item])[0]
