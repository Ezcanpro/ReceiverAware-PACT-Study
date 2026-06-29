import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from data import load_hotpotqa
from methods.baselines import BaselineMethod
from methods.pact import PACTMethod
from methods.receiver_aware_pact import ReceiverAwarePACTMethod
from models import ModelWrapper
from utils import auto_device, load_dotenv, set_seed


METHOD_LABELS = {
    "full_content": "Full Content",
    "brief_summary": "Brief Summary",
    "artifact_only": "Artifact Only",
    "pact": "PACT",
    "receiver_aware_pact": "Receiver-aware PACT",
}

METHOD_NOTES = {
    "full_content": "High-information baseline that shares broad local evidence.",
    "brief_summary": "Compressed natural-language communication baseline.",
    "artifact_only": "Minimal artifact baseline; intentionally drops most state.",
    "pact": "Structured ACTION / STATE / RESULT communication.",
    "receiver_aware_pact": "Receiver-conditioned ACTION / STATE / RESULT communication.",
}


def load_existing(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, record: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _prompt_tokens(row: Dict) -> int:
    return sum(len(agent.get("input_tokens", [])) for agent in row.get("agents", []))


def _completion_tokens(row: Dict) -> int:
    return sum(agent.get("output_tokens", 0) for agent in row.get("agents", []))


def _message_chars(row: Dict) -> int:
    return sum(len(agent.get("output", "")) for agent in row.get("agents", []))


def summarize(method: str, records: List[Dict], total_time: float, model_name: str) -> Dict:
    n = len(records)
    correct = sum(1 for row in records if row.get("correct"))
    avg_f1 = sum(row.get("f1", 0.0) for row in records) / n if n else 0.0
    avg_comm = sum(row.get("communication_tokens", 0) for row in records) / n if n else 0.0
    avg_total = sum(row.get("total_tokens", 0) for row in records) / n if n else 0.0
    avg_prompt = sum(_prompt_tokens(row) for row in records) / n if n else 0.0
    avg_completion = sum(_completion_tokens(row) for row in records) / n if n else 0.0
    total_messages = sum(len(row.get("agents", [])) for row in records)
    avg_message_chars = sum(_message_chars(row) for row in records) / total_messages if total_messages else 0.0
    avg_turns = sum(len(row.get("agents", [])) for row in records) / n if n else 0.0
    avg_specificity = sum(row.get("avg_receiver_specificity_score", 0.0) for row in records) / n if n else 0.0
    return {
        "Method": METHOD_LABELS[method],
        "method": method,
        "Task / Setting": f"HotpotQA dev-distractor split-evidence, first {n} samples",
        "task_or_setting": f"HotpotQA dev-distractor split-evidence, first {n} samples",
        "Model": model_name,
        "model": model_name,
        "Num Samples": n,
        "num_samples": n,
        "Exact Match": round(correct / n, 4) if n else 0.0,
        "success_rate": round(correct / n, 4) if n else 0.0,
        "Average F1": round(avg_f1, 4),
        "performance": round(avg_f1, 4),
        "Correct": correct,
        "Avg Communication Tokens": round(avg_comm, 1),
        "avg_tokens": round(avg_total, 1),
        "avg_prompt_tokens": round(avg_prompt, 1),
        "avg_completion_tokens": round(avg_completion, 1),
        "Avg Total Tokens": round(avg_total, 1),
        "avg_message_chars": round(avg_message_chars, 1),
        "Avg Turns": round(avg_turns, 2),
        "Total Time": round(total_time, 2),
        "Time Per Sample": round(total_time / n, 4) if n else 0.0,
        "avg_latency": round(total_time / n, 4) if n else 0.0,
        "Tokens Per Correct Answer": round((avg_comm * n) / correct, 1) if correct else "inf",
        "tokens_per_success": round((avg_total * n) / correct, 1) if correct else "inf",
        "receiver_specificity_score": round(avg_specificity, 4) if method == "receiver_aware_pact" else "N/A",
        "selected_information_units": "see receiver_aware_messages.jsonl" if method == "receiver_aware_pact" else "N/A",
        "Notes": METHOD_NOTES[method],
        "notes": METHOD_NOTES[method],
    }


def build_method(method: str, model: ModelWrapper, args):
    if method == "pact":
        return PACTMethod(
            model,
            max_new_tokens_each=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            generate_bs=1,
            max_turns=args.max_turns,
            args=args,
        )
    if method == "receiver_aware_pact":
        return ReceiverAwarePACTMethod(
            model,
            max_new_tokens_each=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            generate_bs=1,
            max_turns=args.max_turns,
            args=args,
            receiver_profiles_path=args.receiver_profiles,
        )
    return BaselineMethod(
        model,
        method,
        max_new_tokens_each=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        generate_bs=1,
        max_turns=args.max_turns,
        args=args,
    )


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run API-backed HotpotQA communication comparison.")
    parser.add_argument("--data_path", default="data/hotpot_dev_distractor_v1.json")
    parser.add_argument("--max_samples", type=int, default=10)
    parser.add_argument("--methods", nargs="+", default=["full_content", "brief_summary", "artifact_only", "pact"],
                        choices=list(METHOD_LABELS))
    parser.add_argument("--output_prefix", default=None)
    parser.add_argument("--model_provider", default=os.getenv("MODEL_PROVIDER", "openai"))
    parser.add_argument("--model_name", default=os.getenv("OPENAI_MODEL", "your-model-name"))
    parser.add_argument("--openai_base_url", default=os.getenv("OPENAI_BASE_URL"))
    parser.add_argument("--openai_model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--openai_api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--api_timeout", type=int, default=180)
    parser.add_argument("--receiver_profiles", default="configs/receiver_profiles.json")
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    dataset = list(load_hotpotqa(args.data_path, shuffle_seed=args.seed))[: args.max_samples]
    prefix = args.output_prefix or f"results/hotpotqa{args.max_samples}"

    model = ModelWrapper(args.model_name, auto_device("cpu"), use_vllm=False, args=args)
    summaries = []

    for method in args.methods:
        out_path = Path(f"{prefix}_{method}.jsonl")
        records = load_existing(out_path) if args.resume else []
        done_ids = {row.get("id") for row in records}
        method_runner = build_method(method, model, args)
        start = time.time()
        print(f"\n=== Running {METHOD_LABELS[method]} ({len(records)}/{len(dataset)} already done) ===")

        for idx, item in enumerate(dataset, start=1):
            if item.get("id") in done_ids:
                continue
            sample_start = time.time()
            try:
                result = method_runner.run_item(item)
                result["method"] = method
                result["sample_index"] = idx
                result["elapsed_sec"] = round(time.time() - sample_start, 4)
                append_jsonl(out_path, result)
                if method == "receiver_aware_pact":
                    receiver_path = Path(f"{prefix}_receiver_aware_messages.jsonl")
                    for message_record in result.get("receiver_aware_messages", []):
                        append_jsonl(receiver_path, {
                            "sample_index": idx,
                            "id": result.get("id", ""),
                            "question": result.get("question", ""),
                            **message_record,
                        })
                records.append(result)
                print(
                    f"{METHOD_LABELS[method]} {idx}/{len(dataset)} "
                    f"EM={result.get('correct')} F1={result.get('f1', 0.0):.3f} "
                    f"comm={result.get('communication_tokens')}"
                )
            except Exception as exc:
                error_record = {
                    "id": item.get("id", ""),
                    "question": item.get("raw_question", ""),
                    "method": method,
                    "sample_index": idx,
                    "error": str(exc),
                    "elapsed_sec": round(time.time() - sample_start, 4),
                }
                append_jsonl(out_path.with_suffix(".errors.jsonl"), error_record)
                print(f"{METHOD_LABELS[method]} {idx}/{len(dataset)} ERROR: {exc}")
                raise

        total_time = time.time() - start
        summaries.append(summarize(method, records, total_time, model.model_name))

    full_tokens = next((row["avg_tokens"] for row in summaries if row["method"] == "full_content"), None)
    pact_tokens = next((row["avg_tokens"] for row in summaries if row["method"] == "pact"), None)
    pact_perf = next((row["performance"] for row in summaries if row["method"] == "pact"), None)
    for row in summaries:
        row["token_reduction_vs_full"] = (
            round(1 - row["avg_tokens"] / full_tokens, 4) if full_tokens and isinstance(row["avg_tokens"], (int, float)) else "N/A"
        )
        row["token_reduction_vs_pact"] = (
            round(1 - row["avg_tokens"] / pact_tokens, 4) if pact_tokens and isinstance(row["avg_tokens"], (int, float)) else "N/A"
        )
        row["performance_delta_vs_pact"] = (
            round(row["performance"] - pact_perf, 4) if pact_perf is not None and isinstance(row["performance"], (int, float)) else "N/A"
        )

    csv_path = Path(f"{prefix}_comparison.csv")
    json_path = Path(f"{prefix}_comparison.json")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    json_path.write_text(json.dumps({
        "experiment": "api-backed HotpotQA communication comparison",
        "data_path": args.data_path,
        "max_samples": args.max_samples,
        "model": model.model_name,
        "methods": args.methods,
        "summary": summaries,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    token_usage_path = Path(f"{prefix}_token_usage.csv")
    with token_usage_path.open("w", encoding="utf-8", newline="") as f:
        token_fields = [
            "Method",
            "avg_tokens",
            "avg_prompt_tokens",
            "avg_completion_tokens",
            "Avg Communication Tokens",
            "avg_message_chars",
            "token_reduction_vs_full",
            "token_reduction_vs_pact",
            "tokens_per_success",
        ]
        writer = csv.DictWriter(f, fieldnames=token_fields)
        writer.writeheader()
        writer.writerows([{key: row.get(key, "N/A") for key in token_fields} for row in summaries])

    if any(row["method"] == "receiver_aware_pact" for row in summaries):
        receiver_path = Path(f"{prefix}_receiver_aware_messages.jsonl")
        generic_receiver_path = Path("results/receiver_aware_messages.jsonl")
        if receiver_path.exists():
            generic_receiver_path.write_text(receiver_path.read_text(encoding="utf-8"), encoding="utf-8")
        Path("results/token_usage.csv").write_text(token_usage_path.read_text(encoding="utf-8"), encoding="utf-8")
        Path("results/summary.csv").write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
        Path("results/summary.json").write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")

    print("\n=== Summary ===")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")
    print(f"Saved: {token_usage_path}")


if __name__ == "__main__":
    main()
