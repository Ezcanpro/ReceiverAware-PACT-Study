# Receiver-aware PACT HotpotQA5 Results

This folder contains a 5-sample API-backed small-scale comparison for Receiver-aware PACT.

## Files

```text
receiver_aware_hotpotqa5_comparison.csv
receiver_aware_hotpotqa5_comparison.json
receiver_aware_hotpotqa5_token_usage.csv
summary.csv
summary.json
token_usage.csv
run_log.md
```

Detailed per-sample `.jsonl` traces remain local and are ignored before publication because they may include full prompts, dataset context, and raw model outputs.

## Summary

| Method | EM | F1 | Avg Comm Tokens | Avg Total Tokens | Token Reduction vs PACT | Tokens / Success | Time / Sample |
| ------ | --: | --: | ---------------: | ---------------: | ----------------------: | ---------------: | ------------: |
| Full Content | 0.60 | 0.7743 | 333.8 | 3731.6 | 0.0514 | 6219.3 | 23.4822s |
| Brief Summary | 0.60 | 0.8167 | 150.8 | 3311.8 | 0.1582 | 5519.7 | 20.9380s |
| Artifact Only | 0.60 | 0.8071 | 100.6 | 3184.6 | 0.1905 | 5307.7 | 20.1180s |
| PACT | 0.60 | 0.8100 | 312.8 | 3934.0 | 0.0000 | 6556.7 | 23.0977s |
| Receiver-aware PACT | 0.60 | 0.7743 | 367.0 | 3704.8 | 0.0583 | 6174.7 | 22.3223s |

## Reading

Receiver-aware PACT is runnable and produces receiver-conditioned ACTION / STATE / RESULT messages. It reduced total tokens versus fixed PACT by about 5.83% in this small run, but it did not improve F1. Brief Summary was strongest on this 5-sample subset.

This result should be treated as a diagnostic milestone, not a final research claim. The next step is to improve information-unit selection and run 10-20 samples.
