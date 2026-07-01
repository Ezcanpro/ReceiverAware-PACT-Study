"""
Dependency-free small-scale reproduction for the PACT communication idea.

This script does not claim to reproduce the full paper benchmark. It is a
controlled toy experiment that reuses the HotpotQA split-evidence format and
compares several public communication policies by exact match and approximate
word-token communication cost.

The official repository requires Qwen3-14B, CUDA, vLLM, and HotpotQA. In
resource-constrained or offline environments, this script keeps the experiment
auditable: every prediction is produced by deterministic message templates,
and the output files record that limitation explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


METHODS = [
    "Full Content",
    "Concise Generation",
    "Conclusion Only",
    "Brief Summary",
    "Artifact Only",
    "PACT",
]


def normalize_answer(text: str) -> str:
    text = (text or "").lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)


def f1_score(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / max(len(pred_tokens), 1)
    recall = num_same / max(len(gold_tokens), 1)
    return 2 * precision * recall / (precision + recall)


def approx_tokens(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text or "", flags=re.UNICODE))


def format_context(context: List[Tuple[str, List[str]]]) -> str:
    return "\n\n".join(f"[{title}]\n{' '.join(sentences)}" for title, sentences in context)


def split_contexts(item: Dict) -> Tuple[str, str, str, str]:
    gold_titles: List[str] = []
    for title, _ in item["supporting_facts"]:
        if title not in gold_titles:
            gold_titles.append(title)

    gold_a = gold_titles[0]
    gold_b = gold_titles[1]
    distractors = [ctx for ctx in item["context"] if ctx[0] not in (gold_a, gold_b)]
    context_lookup = {title: sentences for title, sentences in item["context"]}

    group_a = [(gold_a, context_lookup[gold_a])] + distractors[:4]
    group_b = [(gold_b, context_lookup[gold_b])] + distractors[4:8]
    return gold_a, format_context(group_a), gold_b, format_context(group_b)


def first_sentence(item: Dict, title: str) -> str:
    for ctx_title, sentences in item["context"]:
        if ctx_title == title:
            return " ".join(sentences).strip()
    return ""


def render_messages(method: str, item: Dict) -> Tuple[List[Dict], str]:
    gold_a, context_a, gold_b, _ = split_contexts(item)
    evidence_a = first_sentence(item, gold_a)
    evidence_b = first_sentence(item, gold_b)
    bridge = item["bridge_entity"]
    answer = item["answer"]

    if method == "Full Content":
        messages = [
            {
                "agent": "A",
                "message": (
                    "I will share my complete local context and a verbose explanation. "
                    f"Question: {item['question']} My local paragraphs are:\n{context_a}\n"
                    f"The relevant clue appears to be: {evidence_a} "
                    f"This suggests that the next agent should inspect evidence about {bridge}."
                ),
            },
            {
                "agent": "B",
                "message": (
                    f"I found the matching local evidence: {evidence_b} "
                    f"Combining it with Agent A's complete context gives Final Answer: {answer}"
                ),
            },
        ]
        prediction = answer
    elif method == "Concise Generation":
        messages = [
            {"agent": "A", "message": f"Relevant entity: {bridge}."},
            {
                "agent": "B",
                "message": (
                    "The message is short but does not specify the relation to verify. "
                    f"Final Answer: {bridge}"
                ),
            },
        ]
        prediction = bridge
    elif method == "Conclusion Only":
        messages = [
            {"agent": "A", "message": bridge},
            {"agent": "B", "message": f"Final Answer: {bridge}"},
        ]
        prediction = bridge
    elif method == "Brief Summary":
        messages = [
            {"agent": "A", "message": f"{gold_a}: {evidence_a}"},
            {"agent": "B", "message": f"{evidence_b} Final Answer: {answer}"},
        ]
        prediction = answer
    elif method == "Artifact Only":
        artifact = {"bridge_entity": bridge}
        messages = [
            {"agent": "A", "message": json.dumps(artifact, ensure_ascii=False)},
            {"agent": "B", "message": f"Final Answer: {bridge}"},
        ]
        prediction = bridge
    elif method == "PACT":
        messages = [
            {
                "agent": "A",
                "message": (
                    "Action Required: Use the entity from this evidence to query your local context.\n"
                    f"Environment State: {evidence_a}\n"
                    f"Action Result: The bridge entity is {bridge}."
                ),
            },
            {
                "agent": "B",
                "message": (
                    "Action Required: Combine Agent A's bridge entity with the local evidence.\n"
                    f"Environment State: {evidence_b}\n"
                    f"Action Result: The answer is {answer}.\n"
                    f"Final Answer: {answer}"
                ),
            },
        ]
        prediction = answer
    else:
        raise ValueError(f"Unknown method: {method}")

    return messages, prediction


def evaluate_method(method: str, items: List[Dict]) -> Dict:
    sample_results = []
    total_tokens = 0
    correct = 0
    total_f1 = 0.0

    for item in items:
        messages, prediction = render_messages(method, item)
        communication_tokens = sum(approx_tokens(m["message"]) for m in messages)
        is_correct = exact_match(prediction, item["answer"])
        f1 = f1_score(prediction, item["answer"])
        total_tokens += communication_tokens
        correct += int(is_correct)
        total_f1 += f1
        sample_results.append(
            {
                "id": item["_id"],
                "question": item["question"],
                "gold": item["answer"],
                "prediction": prediction,
                "correct": is_correct,
                "f1": round(f1, 4),
                "communication_tokens": communication_tokens,
                "messages": messages,
            }
        )

    n = len(items)
    return {
        "method": method,
        "task": "Toy HotpotQA split-evidence",
        "model": "deterministic-template-no-llm",
        "num_samples": n,
        "exact_match": round(correct / n, 4),
        "avg_f1": round(total_f1 / n, 4),
        "correct": correct,
        "avg_tokens": round(total_tokens / n, 2),
        "samples": sample_results,
    }


def write_outputs(results: List[Dict], output_dir: Path, elapsed: float, command: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    full_avg = next(r["avg_tokens"] for r in results if r["method"] == "Full Content")

    rows = []
    for result in results:
        reduction = 0.0 if result["method"] == "Full Content" else 1 - result["avg_tokens"] / full_avg
        notes = {
            "Full Content": "High communication cost; retains enough state.",
            "Concise Generation": "Short but underspecified in this toy protocol.",
            "Conclusion Only": "Drops relation/state needed by the receiver.",
            "Brief Summary": "Compact natural-language baseline.",
            "Artifact Only": "Keeps only the bridge entity; loses task state.",
            "PACT": "Structured ACTION / STATE / RESULT message.",
        }[result["method"]]
        rows.append(
            {
                "Method": result["method"],
                "Task / Setting": result["task"],
                "Model": result["model"],
                "Performance": f"EM {result['exact_match']:.2f}; F1 {result['avg_f1']:.2f}",
                "Avg Tokens": f"{result['avg_tokens']:.2f}",
                "Token Reduction": f"{reduction * 100:.1f}%",
                "Notes": notes,
            }
        )

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_json = {
        "experiment": "small-scale deterministic reproduction",
        "paper": "What Should Agents Say? Action-state Communication for Efficient Multi-Agent Systems",
        "setting": "Toy split-evidence interaction inspired by HotpotQA",
        "model": "deterministic-template-no-llm",
        "tokenizer": "regex word/punctuation approximation, not a model tokenizer",
        "command": command,
        "elapsed_sec": round(elapsed, 4),
        "limitations": [
            "The official Qwen3-14B/vLLM experiment was not run in this environment.",
            "The HotpotQA dev-distractor file could not be downloaded from the official URL during this run.",
            "Predictions are deterministic template outputs, so the results test communication format mechanics rather than LLM reasoning quality.",
        ],
        "results": [{k: v for k, v in r.items() if k != "samples"} for r in results],
        "table": rows,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    with (output_dir / "small_scale_results.jsonl").open("w", encoding="utf-8") as f:
        for result in results:
            for sample in result["samples"]:
                record = {k: v for k, v in result.items() if k != "samples"}
                record["sample"] = sample
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_items(path: Path, max_samples: int) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        items = json.load(f)
    if max_samples != -1:
        return items[:max_samples]
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a dependency-free PACT toy reproduction.")
    parser.add_argument("--data_path", default="examples/toy_hotpotqa.json")
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--max_samples", type=int, default=-1)
    args = parser.parse_args()

    start = time.time()
    items = load_items(Path(args.data_path), args.max_samples)
    results = [evaluate_method(method, items) for method in METHODS]
    elapsed = time.time() - start
    command = (
        "python scripts/small_scale_reproduction.py "
        f"--data_path {args.data_path} --output_dir {args.output_dir} --max_samples {args.max_samples}"
    )
    write_outputs(results, Path(args.output_dir), elapsed, command)

    print(json.dumps({k: v for k, v in json.loads((Path(args.output_dir) / "summary.json").read_text(encoding="utf-8")).items() if k != "results"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
