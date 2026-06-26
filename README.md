# RoleAware-MultiAgent-CodeGen

Personal study repository for role-aware multi-agent communication experiments based on PACT and Receiver-aware PACT.

This working copy reproduces and extends **PACT: Protocolized Action-state Communication and Transmission** from the paper **What Should Agents Say? Action-state Communication for Efficient Multi-Agent Systems**.

This repository is for **personal experimental learning and research practice**. It is not an official implementation of the paper and does not claim to reproduce the full benchmark results. The original PACT experiment asks how agents should communicate useful state instead of forwarding uncontrolled free-form outputs. This project keeps that idea, adds API-backed HotpotQA comparisons, and introduces an experimental **Receiver-aware PACT** strategy.

## Core Idea

PACT controls what enters the public communication channel between agents. Instead of sending a whole private response, a public handoff is projected into:

* **ACTION**: what the sender did, or what the receiver should do next.
* **STATE**: the evidence, task state, tool result, or environment feedback supporting the action.
* **RESULT**: the reusable output produced by the sender.

Original PACT answers the question "what should agents say?" by projecting raw agent outputs into ACTION / STATE / RESULT messages. However, it applies a relatively unified communication schema. In role-specialized multi-agent systems, different receivers require different information granularity and formats. Receiver-aware PACT extends PACT by conditioning the action-state message on the receiver's role, task requirements, and current execution state. This turns inter-agent communication from a generic structured handoff into a receiver-specific adaptive handoff.

In plain terms, this extension studies:

```text
For which receiver agent, what should be said, at what granularity, and in what format?
```

This is not a new large multi-agent platform. It is a lightweight experimental carrier for studying adaptive inter-agent communication. Code-generation roles such as Coder, Tester, Reviewer, and Final are included in the receiver profile design, but the current executable experiment uses HotpotQA split-evidence QA.

## Implemented Modules

Receiver-aware PACT was added with small, modular changes:

* `configs/receiver_profiles.json`: receiver role profiles and role aliases.
* `communication/information_units.py`: decomposes task, sender output, state, and history into information units.
* `communication/granularity.py`: chooses low, medium, or high message granularity.
* `communication/receiver_aware_pact.py`: builds receiver-conditioned ACTION / STATE / RESULT messages.
* `methods/receiver_aware_pact.py`: runs Receiver-aware PACT in the HotpotQA split-evidence loop.
* `scripts/run_receiver_aware_offline.py`: offline adapter smoke test using existing PACT records.
* `scripts/run_api_comparison.py`: supports `receiver_aware_pact` and writes comparison summaries.

The original `pact` path is preserved and can still be run.

## API Backend

The experiments can use any OpenAI-compatible model endpoint configured locally:

```env
MODEL_PROVIDER=openai
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://your-openai-compatible-endpoint.example/v1
OPENAI_MODEL=your-model-name
```

The real API key and private endpoint belong only in local `.env`. They are ignored by `.gitignore` and should not be printed, logged, or committed. `.env.example` contains placeholders only.

The service reports a large context limit, but these HotpotQA experiments do **not** need 1M context. The local machine only loads data, builds prompts, calls the remote API, saves results, and computes metrics. Local CUDA GPU memory is not used for model inference.

## Data

Dataset:

```text
data/hotpot_dev_distractor_v1.json
```

This is HotpotQA dev-distractor with 7405 examples. The official CMU URL returned `502 Bad Gateway` in this environment, so the same file was obtained from a mirror and validated locally.

## Compared Methods

* **Full Content**: high-information baseline that passes broader local evidence and context.
* **Brief Summary**: concise natural-language summary baseline.
* **Artifact Only**: minimal artifact baseline, such as entity or answer candidate.
* **PACT**: fixed ACTION / STATE / RESULT protocol.
* **Receiver-aware PACT**: ACTION / STATE / RESULT conditioned on receiver role, selected information units, and granularity.

In the current HotpotQA setup, intermediate receiver role is `EvidenceAgent`, and the final receiver role is `Final`.

## How to Run

Baseline and PACT 20-sample comparison:

```powershell
.\.venv\Scripts\python.exe scripts\run_api_comparison.py --max_samples 20 --output_prefix results\hotpotqa20 --max_turns 4 --max_new_tokens 1024 --temperature 0 --top_p 1 --resume
```

Receiver-aware PACT smoke test:

```powershell
.\.venv\Scripts\python.exe scripts\run_api_comparison.py --max_samples 2 --methods receiver_aware_pact --output_prefix results\receiver_aware_smoke2_api --max_turns 4 --max_new_tokens 768 --temperature 0 --top_p 1
```

Receiver-aware small-scale comparison:

```powershell
.\.venv\Scripts\python.exe scripts\run_api_comparison.py --max_samples 5 --methods full_content brief_summary artifact_only pact receiver_aware_pact --output_prefix results\receiver_aware_hotpotqa5 --max_turns 4 --max_new_tokens 768 --temperature 0 --top_p 1 --resume
```

Offline adapter smoke test without new API calls:

```powershell
.\.venv\Scripts\python.exe scripts\run_receiver_aware_offline.py --source_jsonl results\hotpotqa10_pact.jsonl --limit 5
```

## Output Files

Published receiver-aware comparison outputs:

```text
results/receiver_aware_hotpotqa5_comparison.csv
results/receiver_aware_hotpotqa5_comparison.json
results/receiver_aware_hotpotqa5_token_usage.csv
results/summary.csv
results/summary.json
results/token_usage.csv
results/run_log.md
```

Detailed per-sample `.jsonl` traces are generated locally but ignored by default before publication. They can contain full prompts, dataset context, and raw model outputs, so the public repository keeps only summaries and documentation.

## Latest Receiver-aware Result

This is a 5-sample API-backed small-scale experiment. It is a diagnostic result, not a full benchmark reproduction.

| Method | EM | F1 | Avg Comm Tokens | Avg Total Tokens | Token Reduction vs PACT | Tokens / Success | Time / Sample | Notes |
| ------ | --: | --: | ---------------: | ---------------: | ----------------------: | ---------------: | ------------: | ----- |
| Full Content | 0.60 | 0.7743 | 333.8 | 3731.6 | 0.0514 | 6219.3 | 23.4822s | High-information baseline |
| Brief Summary | 0.60 | 0.8167 | 150.8 | 3311.8 | 0.1582 | 5519.7 | 20.9380s | Best F1 and lowest practical total-token cost in this run |
| Artifact Only | 0.60 | 0.8071 | 100.6 | 3184.6 | 0.1905 | 5307.7 | 20.1180s | Shortest communication, but very little state |
| PACT | 0.60 | 0.8100 | 312.8 | 3934.0 | 0.0000 | 6556.7 | 23.0977s | Fixed ACTION / STATE / RESULT |
| Receiver-aware PACT | 0.60 | 0.7743 | 367.0 | 3704.8 | 0.0583 | 6174.7 | 22.3223s | Receiver-conditioned ACTION / STATE / RESULT |

## Interpretation

The result should be read cautiously.

Receiver-aware PACT did reduce **Avg Total Tokens** compared with fixed PACT by about **5.83%**, but it did **not** improve F1 on this 5-sample run. Brief Summary was strongest here: it had the best F1 and lower total token use. Artifact Only was cheapest, but its message carries very little state and may be less stable on harder samples.

So the honest conclusion is:

```text
Current Receiver-aware PACT is a working research prototype.
It supports receiver-conditioned message construction and logging.
It does not yet prove that Receiver-aware PACT is better than concise summaries.
The next work should improve information-unit selection and granularity rules,
then scale to 30-50 samples before making stronger claims.
```

This is still useful. It shows that "communication optimization" cannot mean simply saying less. Too little information can lose task state, while fixed structure can add overhead. The research target is structured selection of downstream-useful information.

## Metric Glossary

* **EM**: Exact Match. A prediction is correct only if the normalized answer exactly matches the gold answer.
* **F1**: token-level overlap between prediction and gold answer. It gives partial credit when the answer is partly right.
* **Avg Comm Tokens**: average tokens in inter-agent public messages.
* **Avg Total Tokens**: average prompt tokens plus generated tokens used by the method.
* **Avg Prompt Tokens**: average input prompt tokens sent to the model.
* **Avg Completion Tokens**: average output tokens generated by the model.
* **Avg Message Chars**: average character length of agent public messages.
* **Avg Turns**: average number of agent turns per sample.
* **Time / Sample** or **Avg Latency**: average wall-clock seconds per sample.
* **Tokens / Success**: average total tokens spent for each EM-correct sample.
* **Token Reduction vs Full**: relative reduction in Avg Total Tokens compared with Full Content.
* **Token Reduction vs PACT**: relative reduction in Avg Total Tokens compared with fixed PACT.
* **Performance Delta vs PACT**: F1 change compared with fixed PACT.
* **Receiver Specificity Score**: simple rule score for how many selected information units match the receiver profile needs.

## Current Limitations

* Receiver-aware comparison has only been run on 5 HotpotQA samples.
* The 20-sample comparison currently covers Full Content, Brief Summary, Artifact Only, and PACT, but not Receiver-aware PACT.
* The API model is configured locally and may differ from the paper's local Qwen3-14B/vLLM setup.
* Token counts are approximate local counts unless provider-side usage accounting is added.
* Baselines are reproduction baselines implemented in this project, not official paper baselines.
* Current receiver profiles are generic and rule-based; they need task-specific tuning.

## Next Steps

* Run Receiver-aware PACT on 10, 20, then 30-50 samples if API cost is acceptable.
* Add ablations: no granularity, no receiver profile, low-only granularity.
* Improve information-unit extraction for code-generation tasks.
* Add provider-side token usage when the API exposes it.
* Evaluate receiver-aware communication on HumanEval or MBPP with Coder, Tester, Reviewer, and Final roles.

## Citation

```bibtex
@article{huang2026what,
  title={What Should Agents Say? Action-state Communication for Efficient Multi-Agent Systems},
  author={Huang, Chen and Wu, Yuhao and Zhang, Wenxuan},
  journal={arXiv preprint arXiv:2606.05304},
  year={2026}
}
```
