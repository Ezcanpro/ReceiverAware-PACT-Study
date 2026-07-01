# HotpotQA20 API-backed Communication Comparison Results

## 中文快速结论

这次把样本数扩展到了 HotpotQA dev-distractor 前 20 条，并比较了四种通信方法：

```text
Full Content
Brief Summary
Artifact Only
PACT
```

结论并不是“PACT 最好”。更准确地说：

```text
Brief Summary 在这 20 条上表现最好：EM 最高并列、F1 最高、token 明显更省。
PACT 保留了结构化 ACTION / STATE / RESULT，但总 token 最高，说明固定协议有明显开销。
Artifact Only 最省 token，但准确率最低，说明只追求短会丢失必要状态。
Full Content 信息最多，但通信成本最高，也没有带来更好效果。
```

这对后续研究很有用：它说明 PACT 的固定结构不是终点，下一步应该做 **Receiver-aware PACT**，也就是根据接收方 Agent 的角色，只传它真正需要的 ACTION / STATE / RESULT 信息。

## 1. Experiment Setup

This experiment compares four agent-to-agent communication strategies on the first 20 examples of HotpotQA dev-distractor.

```text
Dataset: HotpotQA dev-distractor
Samples: first 20 examples
Setting: split-evidence two-agent interaction
Model: private-openai-compatible-model
Backend: OpenAI-compatible API
Turns: 4 turns per question
Methods: Full Content, Brief Summary, Artifact Only, PACT
```

Run command:

```powershell
.\.venv\Scripts\python.exe scripts\run_api_comparison.py --max_samples 20 --output_prefix results\hotpotqa20 --max_turns 4 --max_new_tokens 1024 --temperature 0 --top_p 1 --resume
```

Because the first 10 examples had already been completed, this run reused `hotpotqa10_*` records and resumed from examples 11-20. The final time metrics were recomputed from the per-sample `elapsed_sec` values in the JSONL files.

## 2. Result Table

| Method | EM | F1 | Avg Comm Tokens | Avg Total Tokens | Tokens / Correct | Time / Sample | Main Observation |
| ------ | --: | --: | ---------------: | ---------------: | ----------------: | ------------: | ---------------- |
| Full Content | 0.65 | 0.8215 | 355.1 | 4240.5 | 546.3 | 23.6525s | Most expensive communication; not more accurate than Brief Summary. |
| Brief Summary | 0.65 | 0.8232 | 152.8 | 3788.6 | 235.1 | 21.0291s | Best balance in this run: same EM as Full Content, lowest cost among high-F1 methods. |
| Artifact Only | 0.50 | 0.6565 | 95.8 | 3640.1 | 191.5 | 20.0261s | Cheapest, but loses too much state and has the weakest performance. |
| PACT | 0.60 | 0.8143 | 301.4 | 4387.6 | 502.3 | 23.1437s | Structured but costly; lower EM than Brief Summary and highest total token use. |

## 3. What the Abbreviations Mean

**EM** means **Exact Match**. It is the strict answer accuracy. A prediction gets 1 only if the normalized predicted answer exactly matches the normalized gold answer.

**F1** means token-level **F1 score**. It measures word overlap between the predicted answer and the gold answer. It is more forgiving than EM.

**Avg Comm Tokens** means **average communication tokens**. This counts the public messages produced by agents and passed through the communication channel.

**Avg Total Tokens** means **average total tokens**. This includes prompt/input tokens plus generated output tokens across all turns.

**Tokens / Correct** means average communication-token cost per exact-match correct answer. Lower is better, but only when accuracy is also acceptable.

**Time / Sample** means average wall-clock time per question for that method.

## 4. Interpretation

The result does not show PACT as the best method in this API-backed HotpotQA20 setting.

PACT achieves:

```text
EM = 0.60
F1 = 0.8143
Avg Comm Tokens = 301.4
Avg Total Tokens = 4387.6
```

Brief Summary achieves:

```text
EM = 0.65
F1 = 0.8232
Avg Comm Tokens = 152.8
Avg Total Tokens = 3788.6
```

So Brief Summary is better than PACT on this 20-sample subset in both accuracy and token efficiency.

The important research signal is not that PACT already wins. The important signal is that fixed ACTION / STATE / RESULT structure introduces real overhead. PACT preserves state, but the fixed schema can over-communicate when the receiver only needs part of the state.

This directly motivates the next research step:

```text
Receiver-aware PACT = keep the benefits of structured communication,
but select only the ACTION / STATE / RESULT information needed by the receiver.
```

## 5. Practical Conclusion

Current conclusion:

```text
PACT is structurally useful but not token-optimal in this run.
Brief Summary is a strong baseline.
Artifact Only is too lossy.
Full Content is too expensive.
Receiver-aware communication is a natural next step.
```

This is a useful negative/diagnostic result. It shows why a fixed communication protocol is not enough and why receiver-aware granularity control matters.

## 6. Output Files

```text
results/hotpotqa20_comparison.csv
results/hotpotqa20_comparison.json
results/hotpotqa20_full_content.jsonl
results/hotpotqa20_brief_summary.jsonl
results/hotpotqa20_artifact_only.jsonl
results/hotpotqa20_pact.jsonl
logs/hotpotqa20_comparison.log
```

## 7. Limitations

* Only 20 examples were evaluated.
* Token counts are approximate regex-based counts in API mode.
* Baseline prompts are reproduction baselines, not official paper baselines.
* The model is `private-openai-compatible-model`, not the paper's local Qwen3-14B/vLLM setup.
* Results should be treated as an API-backed small-subset comparison, not a full paper reproduction.
