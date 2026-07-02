# Receiver-aware PACT 中文说明

## 1. PACT 解决了什么问题

PACT 解决的是多智能体系统中的通信内容控制问题。它不让 Agent 把完整自由文本、冗长历史或私有推理直接传给下游，而是把公开通信压成：

```text
ACTION / STATE / RESULT
```

这样下游 Agent 收到的是可执行、可复用、带证据状态的信息。

## 2. 为什么 PACT 还不完全等于老师的 idea

PACT 的消息 schema 相对统一。无论下游是 Coder、Tester、Reviewer 还是 Final，核心格式都是 ACTION / STATE / RESULT。

但老师的 idea 关注的是更细的接收方差异：

```text
不同 Agent 需要不同信息粒度、不同任务解释方式、不同表达格式。
```

因此，固定 PACT 只能回答“Agent 应该结构化地说什么”，还没有充分回答“对不同接收方应该怎么说”。

## 3. Receiver-aware PACT 加入了什么

Receiver-aware PACT 保留 ACTION / STATE / RESULT，但在生成消息前加入三个步骤：

1. **Receiver Profile**：读取接收方角色需要哪些信息；
2. **Information Unit Selection**：从 task、state、sender output、history 中选出有用信息单元；
3. **Granularity Control**：根据 receiver 和当前状态决定 low / medium / high 粒度。

最终，同一个 sender output 传给不同 receiver 时，会生成不同版本的 ACTION / STATE / RESULT。

## 4. 如何体现“对什么智能体，说什么话”

例如在代码生成任务中：

给 **Coder**：

* 重点传函数签名、需求、算法思路、边界条件；
* 不传冗长测试日志和完整对话。

给 **Tester**：

* 重点传当前代码、输入范围、约束、边界情况；
* 输出应方便生成测试用例。

给 **Reviewer**：

* 重点传原始任务、当前代码、测试结果、失败用例和风险点；
* 输出应是问题列表和修改建议。

给 **Final / Solver**：

* 重点传最终需要整合的答案候选、关键证据、修复建议；
* 输出应是最终答案或最终代码。

当前 HotpotQA 实验里使用了更轻量的角色：

```text
EvidenceAgent -> 负责整合局部证据
Final -> 负责输出最终答案
```

## 5. 实验设计

当前比较五种通信策略：

* Full Content：高信息量 baseline；
* Brief Summary：统一简短摘要；
* Artifact Only：只传最小 artifact；
* PACT：固定 ACTION / STATE / RESULT；
* Receiver-aware PACT：接收方定制 ACTION / STATE / RESULT。

实验数据是 HotpotQA dev-distractor，当前 receiver-aware 小规模实验使用前 5 条样本。每条样本最多 4 轮。

## 6. 实验结果说明

5 样本结果如下：

| Method | EM | F1 | Avg Total Tokens | Token Reduction vs PACT |
| ------ | --: | --: | ---------------: | ----------------------: |
| Full Content | 0.60 | 0.7743 | 3731.6 | 0.0514 |
| Brief Summary | 0.60 | 0.8167 | 3311.8 | 0.1582 |
| Artifact Only | 0.60 | 0.8071 | 3184.6 | 0.1905 |
| PACT | 0.60 | 0.8100 | 3934.0 | 0.0000 |
| Receiver-aware PACT | 0.60 | 0.7743 | 3704.8 | 0.0583 |

这个结果说明：

* Receiver-aware PACT 已经跑通；
* 它相比固定 PACT 降低了约 5.83% 总 token；
* 但它的 F1 低于 PACT 和 Brief Summary；
* 当前还不能声称 Receiver-aware PACT 更好；
* 更合理的结论是：方法框架成立，但信息选择规则还需要优化。

## 7. 为什么这个结果仍然有研究价值

这组结果暴露了一个关键点：通信优化不是“越短越好”。

Artifact Only 很短，但信息状态可能不足。PACT 结构清楚，但固定 schema 会带来额外开销。Brief Summary 在小样本上很强，但它不是 receiver-specific，也不保证结构稳定。

Receiver-aware PACT 的研究价值在于把问题推进到：

```text
如何根据接收方角色选择下游有用信息，而不是统一压缩或统一展开。
```

## 8. 下一步如何扩展

建议后续工作：

1. 扩展 Receiver-aware PACT 到 10 / 20 / 30-50 条样本；
2. 优化 `Final` 和 `EvidenceAgent` 的 profile；
3. 做 no-profile、no-granularity、low-only 消融；
4. 加入服务端 tokenizer usage；
5. 转到 HumanEval / MBPP，把 Coder、Tester、Reviewer、Final 四种角色真正用起来；
6. 比较“统一 PACT”和“接收方感知 PACT”的差异。
