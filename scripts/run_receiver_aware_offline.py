import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from communication.receiver_aware_pact import build_receiver_aware_pact_message, load_receiver_profiles
from utils import exact_match, extract_answer, f1_score, normalize_answer


def approx_tokens(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text or "", flags=re.UNICODE))


def receiver_for_turn(turn: int, max_turns: int) -> str:
    return "Final" if turn == max_turns - 1 else "EvidenceAgent"


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline smoke test for Receiver-aware PACT adapter.")
    parser.add_argument("--source_jsonl", default="results/hotpotqa10_pact.jsonl")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--output_jsonl", default="results/receiver_aware_offline_smoke.jsonl")
    parser.add_argument("--messages_jsonl", default="results/receiver_aware_messages.jsonl")
    parser.add_argument("--summary_csv", default="results/receiver_aware_offline_summary.csv")
    parser.add_argument("--summary_json", default="results/receiver_aware_offline_summary.json")
    parser.add_argument("--receiver_profiles", default="configs/receiver_profiles.json")
    args = parser.parse_args()

    profiles = load_receiver_profiles(args.receiver_profiles)
    rows = [
        json.loads(line)
        for line in Path(args.source_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.limit]

    out_path = Path(args.output_jsonl)
    msg_path = Path(args.messages_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    start = time.time()
    with out_path.open("w", encoding="utf-8") as out_f, msg_path.open("w", encoding="utf-8") as msg_f:
        for sample_index, row in enumerate(rows, start=1):
            history = []
            public_messages = []
            max_turns = len(row.get("agents", []))
            for agent in row.get("agents", []):
                turn = agent.get("turn", 0)
                receiver_agent = receiver_for_turn(turn, max_turns)
                global_state = {
                    "context_part": agent.get("input", ""),
                    "success": row.get("correct"),
                    "level": row.get("level", ""),
                }
                message = build_receiver_aware_pact_message(
                    task={
                        "raw_question": row.get("question", ""),
                        "question": row.get("question", ""),
                        "gold": row.get("gold", ""),
                        "level": row.get("level", ""),
                    },
                    sender_agent=agent.get("name", "Agent"),
                    receiver_agent=receiver_agent,
                    sender_output=agent.get("output", ""),
                    global_state=global_state,
                    history=history,
                    receiver_profiles=profiles,
                )
                metadata = global_state.get("_receiver_aware_metadata", [{}])[-1]
                record = {
                    "sample_index": sample_index,
                    "id": row.get("id", ""),
                    "question": row.get("question", ""),
                    "turn": turn,
                    "sender": agent.get("name", "Agent"),
                    "receiver_agent": receiver_agent,
                    "message": message,
                    **metadata,
                }
                msg_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                history.append({
                    "sender": agent.get("name", "Agent"),
                    "receiver": receiver_agent,
                    "message": message,
                })
                public_messages.append(record)

            final_message = public_messages[-1]["message"] if public_messages else ""
            pred = extract_answer(final_message)
            gold = row.get("gold", "")
            result = {
                "id": row.get("id", ""),
                "question": row.get("question", ""),
                "gold": gold,
                "prediction": normalize_answer(pred),
                "correct": exact_match(pred, gold),
                "f1": f1_score(pred, gold),
                "method": "receiver_aware_pact_offline_adapter",
                "communication_tokens": sum(approx_tokens(msg["message"]) for msg in public_messages),
                "avg_message_chars": round(
                    sum(len(msg["message"]) for msg in public_messages) / max(len(public_messages), 1),
                    1,
                ),
                "avg_receiver_specificity_score": round(
                    sum(msg.get("receiver_specificity_score", 0.0) for msg in public_messages)
                    / max(len(public_messages), 1),
                    4,
                ),
                "receiver_aware_messages": public_messages,
            }
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            results.append(result)

    elapsed = time.time() - start
    n = len(results)
    correct = sum(1 for row in results if row["correct"])
    avg_f1 = sum(row["f1"] for row in results) / n if n else 0.0
    avg_tokens = sum(row["communication_tokens"] for row in results) / n if n else 0.0
    avg_chars = sum(row["avg_message_chars"] for row in results) / n if n else 0.0
    avg_specificity = sum(row["avg_receiver_specificity_score"] for row in results) / n if n else 0.0
    summary = {
        "method": "receiver_aware_pact_offline_adapter",
        "task_or_setting": f"offline adapter smoke from {args.source_jsonl}",
        "model": "N/A - reused existing PACT outputs",
        "num_samples": n,
        "success_rate": round(correct / n, 4) if n else 0.0,
        "avg_tokens": round(avg_tokens, 1),
        "avg_prompt_tokens": "N/A",
        "avg_completion_tokens": "N/A",
        "avg_message_chars": round(avg_chars, 1),
        "token_reduction_vs_full": "N/A",
        "token_reduction_vs_pact": "N/A",
        "avg_latency": round(elapsed / n, 4) if n else 0.0,
        "performance_delta_vs_pact": "N/A",
        "tokens_per_success": round((avg_tokens * n) / correct, 1) if correct else "inf",
        "receiver_specificity_score": round(avg_specificity, 4),
        "notes": "Offline smoke test for receiver-aware adapter; no new API calls.",
    }
    with Path(args.summary_csv).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    Path(args.summary_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
