# Receiver-aware PACT Run Log

Date: 2026-07-01

## Environment

```text
OS: Windows
Shell: PowerShell
Python: project virtualenv at .venv/
Dataset: data/hotpot_dev_distractor_v1.json
Dataset size: 7405 HotpotQA dev-distractor examples
API backend: OpenAI-compatible remote endpoint
Model: private-openai-compatible-model
Local CUDA GPU: not used for model inference
```

The local `.env` contains the real API key and was not printed or copied into logs or documentation. `.env.example` keeps `OPENAI_API_KEY=your_api_key_here`.

## Implementation

Added:

```text
configs/receiver_profiles.json
communication/__init__.py
communication/information_units.py
communication/granularity.py
communication/receiver_aware_pact.py
methods/receiver_aware_pact.py
scripts/run_receiver_aware_offline.py
```

Updated:

```text
scripts/run_api_comparison.py
README.md
docs/中文实验说明.md
docs/Receiver-aware-PACT-中文说明.md
.gitignore
```

## Checks

Python compile check:

```powershell
.\.venv\Scripts\python.exe -m py_compile communication\information_units.py communication\granularity.py communication\receiver_aware_pact.py methods\receiver_aware_pact.py scripts\run_api_comparison.py
```

Result: passed.

## API Notes

The experiment used a local OpenAI-compatible endpoint configured through `.env`. Private endpoint details and concrete model-serving identifiers have been anonymized for publication.

## Offline Adapter Smoke

Command:

```powershell
.\.venv\Scripts\python.exe scripts\run_receiver_aware_offline.py --source_jsonl results\hotpotqa10_pact.jsonl --limit 5
```

Outputs:

```text
results/receiver_aware_offline_smoke.jsonl
results/receiver_aware_offline_summary.csv
results/receiver_aware_offline_summary.json
results/receiver_aware_messages.jsonl
```

Summary:

```text
num_samples: 5
success_rate: 0.6
avg_tokens: 826.8
avg_message_chars: 1097.1
receiver_specificity_score: 1.0
```

This smoke test did not make new API calls. It only tested the receiver-aware adapter on existing PACT outputs.

## API Smoke

Command:

```powershell
.\.venv\Scripts\python.exe scripts\run_api_comparison.py --max_samples 2 --methods receiver_aware_pact --output_prefix results\receiver_aware_smoke2_api --max_turns 4 --max_new_tokens 768 --temperature 0 --top_p 1
```

Outputs:

```text
results/receiver_aware_smoke2_api_comparison.csv
results/receiver_aware_smoke2_api_comparison.json
results/receiver_aware_smoke2_api_receiver_aware_pact.jsonl
results/receiver_aware_smoke2_api_receiver_aware_messages.jsonl
results/receiver_aware_smoke2_api_token_usage.csv
logs/receiver_aware_smoke2_api.log
```

Result: succeeded.

## API Small-scale Comparison

Initial command:

```powershell
.\.venv\Scripts\python.exe scripts\run_api_comparison.py --max_samples 5 --methods full_content brief_summary artifact_only pact receiver_aware_pact --output_prefix results\receiver_aware_hotpotqa5 --max_turns 4 --max_new_tokens 768 --temperature 0 --top_p 1 --resume
```

After inspecting receiver-aware messages, the adapter was compacted to avoid passing unnecessary fields such as full task prompt and previous messages. Receiver-aware PACT was then rerun:

```powershell
.\.venv\Scripts\python.exe scripts\run_api_comparison.py --max_samples 5 --methods receiver_aware_pact --output_prefix results\receiver_aware_hotpotqa5 --max_turns 4 --max_new_tokens 768 --temperature 0 --top_p 1
```

The existing baseline JSONL files and the compacted receiver-aware JSONL were recombined into:

```text
results/receiver_aware_hotpotqa5_comparison.csv
results/receiver_aware_hotpotqa5_comparison.json
results/receiver_aware_hotpotqa5_token_usage.csv
results/summary.csv
results/summary.json
results/token_usage.csv
```

## Final 5-sample Summary

| Method | EM | F1 | Avg Comm Tokens | Avg Total Tokens | Token Reduction vs PACT | Tokens / Success | Time / Sample |
| ------ | --: | --: | ---------------: | ---------------: | ----------------------: | ---------------: | ------------: |
| Full Content | 0.60 | 0.7743 | 333.8 | 3731.6 | 0.0514 | 6219.3 | 23.4822s |
| Brief Summary | 0.60 | 0.8167 | 150.8 | 3311.8 | 0.1582 | 5519.7 | 20.9380s |
| Artifact Only | 0.60 | 0.8071 | 100.6 | 3184.6 | 0.1905 | 5307.7 | 20.1180s |
| PACT | 0.60 | 0.8100 | 312.8 | 3934.0 | 0.0000 | 6556.7 | 23.0977s |
| Receiver-aware PACT | 0.60 | 0.7743 | 367.0 | 3704.8 | 0.0583 | 6174.7 | 22.3223s |

## Interpretation

Receiver-aware PACT is implemented and runnable. On this 5-sample run, it reduces total token use compared with fixed PACT by about 5.83%, but its F1 is lower than PACT and Brief Summary. This is not a win claim. It is a useful diagnostic result showing that receiver-aware selection needs better rules before scaling.

Recommended next run:

```powershell
.\.venv\Scripts\python.exe scripts\run_api_comparison.py --max_samples 10 --methods full_content brief_summary artifact_only pact receiver_aware_pact --output_prefix results\receiver_aware_hotpotqa10 --max_turns 4 --max_new_tokens 768 --temperature 0 --top_p 1 --resume
```
