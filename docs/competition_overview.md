# NVIDIA Nemotron Model Reasoning Challenge — 比赛全面概览

> **比赛链接**: https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/overview  
> **主办方**: NVIDIA × Kaggle  
> **类型**: Featured Prediction Competition  

---

## 目录

1. [比赛概述](#1-比赛概述)
2. [核心目标与任务定义](#2-核心目标与任务定义)
3. [基座模型：Nemotron-3-Nano-30B](#3-基座模型nemotron-3-nano-30b)
4. [数据集详解](#4-数据集详解)
5. [谜题领域分类](#5-谜题领域分类)
6. [提交格式与要求](#6-提交格式与要求)
7. [评估指标与推理参数](#7-评估指标与推理参数)
8. [时间线](#8-时间线)
9. [奖金与奖品](#9-奖金与奖品)
10. [比赛规则与限制](#10-比赛规则与限制)
11. [NVIDIA 提供的资源](#11-nvidia-提供的资源)
12. [社区讨论中的关键策略](#12-社区讨论中的关键策略)
13. [常见陷阱与注意事项](#13-常见陷阱与注意事项)

---

## 1. 比赛概述

本比赛旨在推进大语言模型（LLM）的**推理能力**。参赛者需要使用 NVIDIA 开放的 **Nemotron-3-Nano-30B** 模型作为基座，通过各种技术手段（提示工程、数据筛选/策展、合成数据生成、强化学习 RL、轻量化微调 LoRA 等）来提升模型在一个**全新推理基准测试（benchmark）** 上的表现。

该 benchmark 由 NVIDIA Research 开发，包含多种逻辑推理谜题领域。与传统的预测比赛不同，**参赛者提交的不是 CSV 预测文件，而是一个 LoRA 适配器（adapter）**，提交后由 Kaggle 后端将其加载到基座模型上进行推理评估。

---

## 2. 核心目标与任务定义

### 任务本质
模型需要**从少量示例（few-shot examples）中推断出隐藏的转换规则，并将该规则应用到未见过的输入上**。

### 谜题结构
每个谜题的 prompt 通常包含以下要素：
1. **叙事背景**（通常以 "Alice's Wonderland" 为主题的故事包装，本质上是对抗性噪声）
2. **输入-输出示例**（展示转换规则的 few-shot examples）
3. **目标输入**（需要模型应用推断出的规则来求解的实例）

### 示例

| id | prompt | answer |
|:---|:---|:---|
| `c2945f2c` | "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples: 81+79 = 511; 19-41 = 7; 58-87 = 7. Now, determine the result for: 07*79" | `1976` |

---

## 3. 基座模型：Nemotron-3-Nano-30B

### 架构概要

| 属性 | 详情 |
|:---|:---|
| **全称** | NVIDIA Nemotron-3-Nano-30B-A3B |
| **架构类型** | 混合 Mamba-2 + Transformer 混合专家模型 (MoE) |
| **总参数量** | ~31.6B (316 亿) |
| **活跃参数量** | ~3.5B - 3.6B（每 token 仅激活约 3.5B 参数） |
| **上下文窗口** | 最高 1,000,000 (1M) tokens |
| **层数** | 52 层总计 |
| **Mamba-2 层** | 23 层（高效序列处理和长上下文管理） |
| **MoE 层** | 23 层（128 个路由专家 + 2 个共享专家，Top-6 激活） |
| **注意力层** | 6 个 GQA 层（2 个分组） |
| **模型维度** | 2688 |
| **训练数据** | 25 万亿 tokens |
| **支持语言** | 英语、德语、西班牙语、法语、意大利语、日语及多种编程语言 |
| **推理模式** | 支持 reasoning ON/OFF 模式及可配置的 thinking budgets |

### 关键特点
- **MoE 架构**意味着虽然总参数量庞大，但每次推理只激活约 3.5B 参数，计算效率极高
- **Mamba-2 层**适合处理长序列，有助于复杂 Chain-of-Thought (CoT) 推理
- 在 Kaggle 上可通过 **Kaggle Models** 获取该模型

---

## 4. 数据集详解

### 4.1 官方提供的文件

| 文件 | 列 | 大小 | 行数 | 说明 |
|:---|:---|:---|:---|:---|
| `train.csv` | `id`, `prompt`, `answer` | 3.07 MB | **9,500 行** | 训练集，包含谜题的完整 prompt 和正确答案 |
| `test.csv` | `id`, `prompt` | 1.46 KB | **3 行** | 公开测试集（仅占位）；**真正评测使用的是一个更大的隐藏测试集** |

> ⚠️ 公开 `test.csv` 仅含 3 条数据，与 `train.csv` 的前 3 条 ID 相同，不含 `answer` 列。最终评分基于 Kaggle 后端的隐藏测试集。

### 4.2 列定义

| 列名 | 类型 | 说明 |
|:---|:---|:---|
| `id` | 字符串 | 8 位十六进制唯一标识符（如 `00066667`, `000b53cf`），所有 9,500 个 ID 均唯一 |
| `prompt` | 字符串 | 谜题的完整文本，包含叙事背景 + few-shot 示例 + 待求解目标 |
| `answer` | 字符串 | 标准答案（仅训练集有），可以是二进制串、数值、或文本 |

### 4.3 Prompt 结构分析

**所有 prompt 均以 "In Alice's Wonderland, ..." 开头**，这是一种对抗性叙事包装。每条 prompt 包含：
1. **叙事背景**：以 Alice's Wonderland 为主题的故事包装（干扰噪声）
2. **Few-shot 示例**：若干 input → output 对，展示隐藏的转换规则
3. **目标问题**：要求模型应用推断出的规则求解新输入

#### Prompt 长度统计

| 统计量 | 值 |
|:---|:---|
| 最短 | 177 字符 |
| 最长 | 510 字符 |
| 平均 | 301 字符 |

#### 每条 Prompt 中的 Few-shot 示例数量分布

| 示例数量 | Prompt 数 | 说明 |
|:---|:---|:---|
| 0 个 | 3,100 | 使用 `=` 或其他分隔符而非 `->` / `becomes`（实际仍有示例） |
| 3 个 | 1,641 | |
| 4 个 | 1,573 | |
| 5 个 | 1,532 | |
| 8 个 | 392 | |
| 9 个 | 407 | |
| 10 个 | 408 | |
| 11 个 | 395 | |

> 📌 "0 个示例"的 prompt 并非真的没有示例，而是使用了 `=` 等其他格式（如代数/方程类和物理类），本质仍是 few-shot 结构。

### 4.4 Answer（答案）分析

#### 答案类型分布

| 类型 | 数量 | 占比 | 说明 |
|:---|:---|:---|:---|
| **文本/字符串** | 4,019 | 42.3% | 如 `cat imagines book`、`XXXVIII`、特殊符号组合 |
| **数值** | 3,879 | 40.8% | 如 `16.65`、`154.62`、`1976` |
| **8-bit 二进制** | 1,602 | 16.9% | 如 `10010111`、`01000011` |

#### 答案长度分布（Top 10）

| 长度 | 出现次数 | 典型类别 |
|:---|:---|:---|
| 5 字符 | 2,790 | 数值（如 `16.65`）、短文本 |
| 8 字符 | 1,615 | 8-bit 二进制串 |
| 4 字符 | 1,320 | 短数值/文本 |
| 3 字符 | 830 | 短答案 |
| 2 字符 | 630 | 如代数结果 `@&` |
| 6 字符 | 510 | |
| 1 字符 | 156 | 单字符答案 |
| 23-30 字符 | ~800 | 长文本答案（加密/密码类解密结果） |

---

## 5. 谜题领域分类

### 5.1 实际数据统计（基于本地 train.csv 分析）

训练数据共 **9,500 条**，分布在 **6 大谜题领域**：

| 领域 | 数量 | 占比 | 答案类型 |
|:---|:---|:---|:---|
| **① 比特操作 (Bit Manipulation)** | 1,602 | 16.9% | 8-bit 二进制串 |
| **② 物理/重力 (Physics/Gravity)** | 1,597 | 16.8% | 浮点数值 |
| **③ 单位转换 (Unit Conversion)** | 1,594 | 16.8% | 浮点数值 |
| **④ 加密/密码 (Encryption/Cipher)** | 1,576 | 16.6% | 英文文本 |
| **⑤ 进制转换 (Numeral System)** | 1,576 | 16.6% | 罗马数字等文本 |
| **⑥ 代数/方程 (Algebra/Equation)** | 1,555 | 16.4% | 特殊符号串 |
| **合计** | **9,500** | **100%** | |

### 5.2 各领域详解与真实示例

#### ① 比特操作 (Bit Manipulation) — 1,602 题

**任务**：给定若干 8-bit 二进制串的 input→output 映射，推断隐藏的位操作规则并应用到新输入。

**涉及的操作**：bit shifts, rotations, XOR, AND, OR, NOT, majority/choice functions 等。

**完整示例**：
```
Prompt:
In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit 
binary numbers. The transformation involves operations like bit shifts, 
rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
01010001 -> 11011101
00001001 -> 01101101
00010101 -> 01010101
11111111 -> 10000001
10011101 -> 01000101
00111011 -> 00001001
10111101 -> 00000101
00100110 -> 10110011

Now, determine the output for: 00110100

Answer: 10010111
```

**策略要点**：必须让模型**逐位串行计算**（"Bit 0: 1&1=1, Bit 1: 0|1=1, ..."），避免并行处理导致幻觉。

---

#### ② 物理/重力 (Physics/Gravity) — 1,597 题

**任务**：Alice's Wonderland 中重力常数被改变，给定若干 (时间t, 距离d) 观测对，根据 `d = 0.5*g*t²` 推断新的 g 值，计算指定 t 对应的 d。

**完整示例**：
```
Prompt:
In Alice's Wonderland, the gravitational constant has been secretly 
changed. Here are some example observations:
For t = 1.37s, distance = 14.92 m
For t = 4.27s, distance = 144.96 m
For t = 3.28s, distance = 85.54 m
For t = 3.67s, distance = 107.09 m
For t = 1.78s, distance = 25.19 m
Now, determine the falling distance for t = 4.95s given d = 0.5*g*t^2.

Answer: 154.62
```

**策略要点**：本质是从 (t, d) 对中反推 g = 2d/t²，然后代入新的 t 计算。属于简单数值推理。

---

#### ③ 单位转换 (Unit Conversion) — 1,594 题

**任务**：给定若干数值的转换示例，推断隐藏的转换系数并应用。

**完整示例**：
```
Prompt:
In Alice's Wonderland, a secret unit conversion is applied to 
measurements. For example:
10.08 m becomes 6.69
17.83 m becomes 11.83
35.85 m becomes 23.79
17.06 m becomes 11.32
31.54 m becomes 20.93
Now, convert the following measurement: 25.09 m

Answer: 16.65
```

**策略要点**：本质是找比例系数 k（output = k × input），从示例中计算即可。

---

#### ④ 加密/密码 (Encryption/Cipher) — 1,576 题

**任务**：给定密文→明文的对照示例，推断加密规则（通常是凯撒密码/字母替换），然后解密新的密文。

**完整示例**：
```
Prompt:
In Alice's Wonderland, secret encryption rules are used on text. 
Here are some examples:
ucoov pwgtfyoqg vorq yrjjoe -> queen discovers near valley
pqrsfv pqorzg wvgwpo trgbjo -> dragon dreams inside castle
gbcpovb tqorbog bxo zrswtrj pffq -> student creates the magical door
bxo sfjpov pqrsfv dfjjfig -> the golden dragon follows
nqwvtogg qorpg bxo zegboqwfcg gotqob -> princess reads the mysterious secret
Now, decrypt the following text: trb wzrswvog hffk

Answer: cat imagines book
```

**策略要点**：需要推断字母替换映射表，通常是固定偏移量的凯撒密码变体。

---

#### ⑤ 进制转换 (Numeral System) — 1,576 题

**任务**：给定数字在不同进制/记数系统中的转换示例，推断目标系统并转换新数字。

**完整示例**：
```
Prompt:
In Alice's Wonderland, numbers are secretly converted into a different 
numeral system. Some examples are given below:
11 -> XI
15 -> XV
94 -> XCIV
19 -> XIX
Now, write the number 38 in the Wonderland numeral system.

Answer: XXXVIII
```

**策略要点**：包括阿拉伯数字→罗马数字、不同进制之间的转换等。需要模型掌握各种记数系统的规则。

---

#### ⑥ 代数/方程 (Algebra/Equation) — 1,555 题

**任务**：使用特殊符号（非标准数学符号）表示方程/运算规则，从示例中推断规则后应用。

**完整示例**：
```
Prompt:
In Alice's Wonderland, a secret set of transformation rules is applied 
to equations. Below are a few examples:
`!*[{ = '"[`
\'*'> = ![@
\'-!` = \\
`!*\& = '@'{
Now, determine the result for: [[-!'

Answer: @&
```

**策略要点**：这类题使用特殊字符作为"数字"和"运算符"，模型需要从示例中推断字符→值的映射以及运算规则，是最抽象的一类。

---

## 6. 提交格式与要求

### 提交文件
- 提交一个 **`submission.zip`** 文件，内含一个 **LoRA 适配器**
- 必须包含 **`adapter_config.json`** 配置文件
- 通常还包含 **`adapter_model.safetensors`** 权重文件

### LoRA 约束
- **适配器 Rank ≤ 32**（不可超过 32）
- 适配器必须与 Nemotron-3-Nano-30B 基座模型兼容

### 答案格式
- 模型生成的回答中，最终答案必须放在 **`\boxed{}`** LaTeX 命令内
- 例如：`\boxed{1976}`

---

## 7. 评估指标与推理参数

### 评估指标
- **Accuracy（准确率）**：正确回答的问题占总问题的比例

### 正确性判定
- 提取的答案与 ground truth **精确字符串匹配**
- 或在 **相对数值容差 10⁻²** 以内

### 答案提取逻辑（优先级从高到低）
1. 优先提取 `\boxed{}` 中的内容
2. 回退到其他启发式模式匹配
3. 最后回退到生成文本中的**最后一个数值**

### 推理参数

| 参数 | 值 |
|:---|:---|
| `max_tokens` | 7680 |
| `temperature` | 0.0 |
| `top_p` | 1.0 |
| `max_model_len` | 8192 |
| `gpu_memory_utilization` | 0.85 |
| **推理引擎** | **vLLM** |

> ⚠️ **注意**: `temperature=0.0` 表示推理完全是确定性的（贪心解码），不存在随机性。这意味着模型的推理质量完全取决于微调的效果。

---

## 8. 时间线

| 日期 | 事件 |
|:---|:---|
| **2026-03-16** | 比赛开始 |
| **2026-04-09** | 中期截止（Open Progress Prize 资格截止） |
| **2026-06-08** | 报名截止（Entry Deadline） |
| **2026-06-15** | 最终提交截止 |
| **2026-06-22** | 最终获奖者公布 |

---

## 9. 奖金与奖品

### 总奖池：约 $106,388

#### 主要排名奖

| 名次 | 现金奖励 | DGX Spark |
|:---|:---|:---|
| 🥇 第1名 | $25,000 | 5 台 |
| 🥈 第2名 | $15,000 | 2 台 |
| 🥉 第3名 | $5,000 | 1 台 |

#### 特别奖项

| 奖项 | 现金奖励 | DGX Spark |
|:---|:---|:---|
| **Open Progress Prize** | $5,000 | 1 台 |
| **Scientific Insight** | $5,000 | 1 台 |
| **Reasoning Efficiency** | $5,000 | 1 台 |
| **Open Source Achievement** | $5,000 | 1 台 |

- **Open Progress Prize**: 根据中期截止日（4月9日）排行榜成绩颁发
- **Open Contribution Awards**: 三个类别分别奖励最佳合成数据方法、最佳 RL 方法和最佳微调方法

### 关于 NVIDIA DGX Spark
- NVIDIA DGX Spark 是一款桌面级 AI 超级计算机
- 搭载 **GB10 Grace Blackwell 超级芯片**
- **128 GB** 统一内存，**4 TB** NVMe SSD
- 高达 **1 PetaFLOP** AI 性能（FP4 稀疏精度）
- 市场价约 **~$3,999/台**
- 支持微调最高 ~70B 参数的模型，推理最高 ~200B 参数的模型

### 获奖资格要求
- **必须**发布一个公开的 Kaggle Notebook
- **必须**提交详细的解决方案文档（write-up），记录所用的数据集、训练技术等

---

## 10. 比赛规则与限制

| 规则 | 详情 |
|:---|:---|
| **团队人数** | 最多 5 人 |
| **每日提交次数** | 5 次/天 |
| **最终提交** | 选择 2 次提交用于最终评判 |
| **计算资源** | 由 NVIDIA Blackwell on Google Cloud 驱动 |
| **外部数据** | 一般允许，但必须披露且遵守比赛许可证（CC BY 4.0） |
| **GPU 访问** | 参赛者可申请 Blackwell GPU 访问 |
| **基准测试许可** | CC BY 4.0 |
| **训练框架** | 无限制，可使用 Hugging Face、Unsloth、Axolotl、NeMo 等任何框架 |

---

## 11. NVIDIA 提供的资源

### 模型
- **Nemotron-3-Nano-30B** 基座模型（通过 Kaggle Models 或 Hugging Face 获取）
- Nemotron 模型家族其他变体

### 工具与库
- **NeMo Framework**: NVIDIA 的开源 LLM 训练框架
  - **NeMo-RL**: 用于强化学习训练
  - **NeMo Curator**: 用于数据筛选和策展
- **NeMo Cookbooks/Recipes**: 官方提供的训练配方和教程

### 计算资源
- NVIDIA Blackwell GPU on Google Cloud（需申请）
- 参赛者也可使用自有资源（如 Colab、Modal、Tinker 等外部 GPU 集群）

---

## 12. 社区讨论中的关键策略

### 12.1 数据策略（最关键）

#### 1) 比特串行计算
- 对于比特操作类谜题，**必须**让模型逐位（bit-by-bit）串行计算
- 例如显式展开："Bit 0: 1&1=1, Bit 1: 0|1=1, ..."
- 并行数组运算会导致 LLM 幻觉和 token 超限

#### 2) 合成数据生成 (Synthetic Data)
- 高分方案通常依赖精心策展的**合成 CoT（Chain-of-Thought）数据**
- 必须确保生成的推理轨迹**多样且高质量**

#### 3) 目标验证
- 不要仅依赖示例进行检验，多个操作可能恰好匹配给出的示例
- 高分参赛者会将候选解决方案对实际测试输入进行验证

#### 4) 格式合规
- 格式污染（多余的括号、分号、不一致的格式）会导致**显著的评分下降**
- CoT 结构必须严格遵循 `\boxed{}` 格式

### 12.2 训练方法链路

推荐的三阶段训练流程：

```
阶段1: SFT (Supervised Fine-Tuning)
  → 灌注基本的推理模式和格式

阶段2: RLVR / GRPO (Reinforcement Learning with Verifiable Rewards)
  → 用强化学习精炼模型在特定算法类别上的推理能力
  → GRPO (Group Relative Policy Optimization) 是关键工具，避免熵崩溃

阶段3: Length Extension (可选)
  → 策展训练数据以支持更长的 CoT 序列
```

### 12.3 基础设施与工作流

- Kaggle 提供 RTX PRO 6000 GPU，拥有96GB显存

---

## 13. 常见陷阱与注意事项

### 13.1 ~0.86 分数瓶颈
- 许多参赛者报告在 **~0.86** 分数附近遭遇瓶颈
- 突破方法：
  - 更结构化的合成 CoT 管线
  - 更好地过滤错误的训练轨迹（许多公开数据集包含错误的数学过程）
  - 高度优化的 GRPO 奖励函数

### 13.2 "格式冲突" 问题
- LoRA 只更新少量权重；如果合成数据迫使推理结构发生剧变，模型会将所有容量用于学习格式而非逻辑
- 解决方案：渐进式格式转换，保持与基座模型的格式兼容

### 13.3 重复 CoT 陷阱
- 在不同问题上使用相同 CoT 模板 → 模型学会忽略"思考"过程 → 退化为随机猜测
- 必须保证 CoT 轨迹的多样性

### 13.4 Tokenizer 问题
- 注意 tokenizer 对复杂数学表达式的处理
- 管理好 token 预算，防止推理在中间被截断

### 13.5 示例匹配的多解性
- 某些转换规则可能有**多个候选操作**恰好都能匹配给定示例
- 需要更深入的推理来区分正确规则

### 13.6 对抗性叙事噪声
- "Alice's Wonderland" 等故事包装是干扰因素
- 最优模型能忽略这些噪声，直接提取底层数学/逻辑转换规则

---



## 附录：快速参考卡

```
┌─────────────────────────────────────────────────┐
│           NVIDIA Nemotron Reasoning Challenge    │
├─────────────────────────────────────────────────┤
│ 基座模型:  Nemotron-3-Nano-30B (MoE, ~31.6B)   │
│ 提交格式:  LoRA adapter (submission.zip)        │
│ LoRA Rank: ≤ 32                                 │
│ 推理引擎:  vLLM                                  │
│ 答案格式:  \boxed{answer}                       │
│ 评估指标:  Accuracy                             │
│ 数值容差:  10^-2                                │
│ max_tokens: 7680                                │
│ temperature: 0.0 (greedy decode)                │
│ max_model_len: 8192                             │
│ 每日提交:  5 次                                  │
│ 最终提交:  2 次                                  │
│ 团队上限:  5 人                                  │
│ 截止日期:  2026-06-15                            │
│ 总奖池:    ~$106,388                             │
└─────────────────────────────────────────────────┘
```
