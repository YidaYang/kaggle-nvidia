# DeepSeek CoT 生成脚本说明

这个文档说明
`make_deepseek_cot_v3_focus_flash_classify_pro_generate.py` 是做什么的、
怎么运行、会生成什么文件，以及这次针对“参考 CoT 不干净”和
“参考 CoT 被截断”两个问题做了哪些保护。

## 脚本用途

这个脚本是用来构造补充 SFT 数据的，不是训练模型本身。

它会调用 DeepSeek，把 NVIDIA puzzle 数据里比较难的题型生成成
“计算器式 / 程序轨迹式”的推理 CoT，后续可以拿这些样本继续做
supervised fine-tuning。

当前重点题型是：

- `cryptarithm_guess`
- `cryptarithm_deduce`
- `equation_numeric_guess`
- `bit_manipulation`

整体流程是：

1. 从 `problem_ids_matched.csv` 读取已有参考题和已有 `generated_cot`。
2. 从 `train.csv` 读取需要生成 CoT 的训练题。
3. 只从答案正确的参考 CoT 里蒸馏每个题型的通用解题模板。
4. 对 train 中没有题型标签的样本，用启发式规则和 DeepSeek Flash 做分类。
5. 每个困难题型按固定数量选择目标样本。
6. 用 DeepSeek Pro 为这些目标样本生成结构化 CoT。
7. 输出 CSV、JSONL 和 SFT messages JSONL，供后续训练使用。

## 输入文件

脚本目前使用的是绝对路径：

```text
BASE_DIR = E:\kaggle\NVIDIA\deepseekCot\v2
PROBLEM_CSV = E:\kaggle\NVIDIA\deepseekCot\v2\problem_ids_matched.csv
TRAIN_CSV = E:\kaggle\NVIDIA\deepseekCot\v2\train.csv
```

`problem_ids_matched.csv` 必须包含：

- `id`
- `prompt`
- `answer`
- `type`
- `generated_cot`

`train.csv` 必须包含：

- `id`
- `prompt`
- `answer`

注意：`problem_ids_matched.csv` 应该是原始参考文件，或者至少是你明确
确认过的参考文件。不要把这个脚本自己生成出来的 CoT 再回填进去当参考源，
否则就会出现“用自己生成的数据再次生成一遍”的 token 浪费问题。

## 输出文件

脚本会在 `BASE_DIR` 下写这些文件：

```text
v3_focus_type_templates.json
v3_focus_hard_cot.csv
v3_focus_hard_cot.jsonl
v3_focus_sft_messages.jsonl
v3_focus_api_cache.jsonl
v3_focus_classify_cache.jsonl
v3_focus_labeled_train.csv
```

其中最适合直接给 SFT pipeline 用的是：

```text
v3_focus_sft_messages.jsonl
```

每条数据大概是这种结构：

- `system`：告诉模型要做谨慎的 puzzle solving。
- `user`：原始题目 prompt。
- `assistant`：DeepSeek 生成的结构化 CoT。

## API 和环境

运行前需要设置 DeepSeek API key：

```powershell
$env:DEEPSEEK_API_KEY="sk-..."
```

可选模型名覆盖：

```powershell
$env:DEEPSEEK_PRO_MODEL="deepseek-v4-pro"
$env:DEEPSEEK_FLASH_MODEL="deepseek-v4-flash"
```

脚本里默认：

- 用 `deepseek-v4-flash` 给未知题型做便宜分类。
- 用 `deepseek-v4-pro` 做模板蒸馏和最终 CoT 生成。

这次本地验证时使用的是 `rl_lab` 环境。如果这个环境缺少 `openai` 包，可以安装：

```powershell
D:\jianglingtian\miniconda3\envs\rl_lab\python.exe -m pip install openai
```

然后用这个环境运行：

```powershell
D:\jianglingtian\miniconda3\envs\rl_lab\python.exe make_deepseek_cot_v3_focus_flash_classify_pro_generate.py
```

## 怎么运行

普通运行：

```powershell
python make_deepseek_cot_v3_focus_flash_classify_pro_generate.py
```

推荐第一次跑之前，先把脚本里的 `TARGET_PER_TYPE` 改小，例如每类只生成
1 到 3 条，先确认输出质量、token 消耗和文件路径都没问题，再扩大规模。

当前默认数量是：

```python
TARGET_PER_TYPE = {
    "cryptarithm_guess": 80,
    "cryptarithm_deduce": 180,
    "equation_numeric_guess": 100,
    "bit_manipulation": 40,
}
```

因为现在参考 CoT 不再截断，prompt 会比旧版本更长，token 消耗也会更高。

## 正确参考 CoT 过滤

原来的问题是：脚本从 `problem_ids_matched.csv` 里挑参考 CoT 时，只看格式分数，
没有强制确认这条 CoT 最后答案是否正确。如果错误 CoT 也进入参考池，模型可能
会学到错误的推理格式或错误的最终答案习惯。

现在脚本新增了正确性过滤。只有同时满足两个条件的参考 CoT 才会被使用：

1. `answer` 字符串出现在 `generated_cot` 中。
2. 从 CoT 末尾提取出来的最终答案和 `answer` 匹配。

最终答案提取会优先看这些格式：

- 最后一个 `\boxed{...}`
- `[Final Answer]` 后面的内容
- `The answer ... is ...` 这类句子
- 最后一行非空文本

对于 `cryptarithm` 这类题，答案里可能有 `{`、`}`、`\` 等特殊字符，
会让 `\boxed{...}` 看起来不规整。因此脚本还加了 fallback：
如果常规解析没匹配上，就检查预期答案是否紧跟在最后一个 `\boxed{` 后面。

如果某个题型过滤后可用参考不足，脚本只使用实际存在的正确参考，不会回退去用
错误 CoT。

## 参考 CoT 不再截断

旧逻辑会把参考 CoT 截断到 1800 字符：

```python
generated_cot_excerpt = generated_cot[:1800]
```

这次已经去掉这个截断。

为了尽量不改 prompt 结构，字段名 `generated_cot_excerpt` 还保留着，
但里面现在放的是完整 `generated_cot`。也就是说：

- `prompt_excerpt` 仍然会截断，因为题目本身太长时需要控一下。
- `generated_cot_excerpt` 不再截断，因为 CoT 后半段往往包含验证、输出格式、
  最终答案样式，正是要让模型学习的部分。

## 启动统计和误用提醒

脚本启动后会打印困难题型的参考 CoT 质量统计，例如：

```text
Hard-type reference CoT quality stats:
  bit_manipulation: total=..., answer_in_cot=..., final_answer_match=..., filtered_out=..., cot_len_gt_1800=...
  cryptarithm_deduce: ...
  cryptarithm_guess: ...
  equation_numeric_guess: ...
```

本地这份数据验证时看到的是：

```text
bit_manipulation: total=1754, answer_in_cot=1752, final_answer_match=1752, filtered_out=2, cot_len_gt_1800=1754
cryptarithm_deduce: total=627, answer_in_cot=627, final_answer_match=627, filtered_out=0, cot_len_gt_1800=0
cryptarithm_guess: total=154, answer_in_cot=154, final_answer_match=154, filtered_out=0, cot_len_gt_1800=0
equation_numeric_guess: total=126, answer_in_cot=120, final_answer_match=108, filtered_out=18, cot_len_gt_1800=126
```

所以在这份本地文件里，1800 字符截断最严重的是：

- `bit_manipulation`
- `equation_numeric_guess`

不是 `cryptarithm_deduce`。不过不同版本的数据可能统计不一样，还是以启动时
打印出来的实际统计为准。

脚本还会检查 `problem_ids_matched.csv` 里是否出现这些疑似“生成输出列”：

- `v2_generated_cot`
- `v3_generated_cot`
- `answer_in_v2_cot`
- `answer_in_v3_cot`
- `old_generated_cot`

如果出现，会打印 warning，提示可能把生成结果又喂回参考源了。

这个 warning 不会自动中断脚本，只是提醒。原因是有些人可能确实想做二轮数据
蒸馏，不能强行阻止。

限制：如果你是把生成 CoT 直接覆盖进原来的 `generated_cot` 列，这个 warning
检测不出来。这个只能靠文件命名、目录隔离和人工确认避免。

## 断点续跑

脚本是按“可以中断后继续”的方式写的：

- API 调用会追加到 `v3_focus_api_cache.jsonl`。
- Flash 分类结果会追加到 `v3_focus_classify_cache.jsonl`。
- 分类后的 train 会保存成 `v3_focus_labeled_train.csv`。
- 每生成一条 CoT，都会增量保存 CSV、JSONL 和 SFT JSONL。

如果 `v3_focus_hard_cot.jsonl` 已经存在，脚本会读取里面已有的
`v2_generated_cot`，已有结果的 `id` 会跳过，避免重复付费。

如果你想从头跑，需要先手动移动或删除旧的 `v3_focus_*` 输出文件。

## 本地验证记录

这次修改后做过这些轻量验证：

```powershell
python -m py_compile make_deepseek_cot_v3_focus_flash_classify_pro_generate.py
```

用本地 CSV 检查了：

- 各 hard type 的正确参考数量。
- `answer` 是否出现在 CoT。
- CoT 末尾最终答案是否能匹配。
- 特殊符号答案，例如反斜杠、花括号、括号。
- `generated_cot_excerpt` 长度是否等于原始 `generated_cot` 长度。

还用 `rl_lab` 环境做过一次极小 DeepSeek smoke test，只调用一次，不跑批量：

```text
model = deepseek-v4-pro
content = '5'
usage_total = 49
```

这个测试只是确认 API 路径和 reasoning 调用能通，不代表批量生成已经跑过。

## 常见问题

### 1. 为什么我又花了很多 token？

先检查：

- `TARGET_PER_TYPE` 是否太大。
- 是否已有 `v3_focus_hard_cot.jsonl`，导致 resume 行为符合预期。
- `problem_ids_matched.csv` 是否误用了生成后的文件。
- 参考 CoT 现在是完整传入，prompt token 会比旧版高。

建议第一次只生成极少量样本。

### 2. 为什么不自动终止疑似回灌？

因为有些二轮蒸馏场景可能确实要读生成数据。脚本只 warning，不强停。
如果要强停，可以把 warning 改成 `raise RuntimeError(...)`。

### 3. 为什么字段还叫 `generated_cot_excerpt`？

为了不大改 prompt 结构。名字沿用旧字段，但内容已经不是 excerpt，
而是完整 `generated_cot`。

### 4. 如果某个题型正确参考很少怎么办？

脚本不会回退使用错误 CoT。该题型模板或最近邻参考就只用能通过检查的样本。
如果为 0，会打印 warning，需要人工检查数据源。

## Git Bash 推送命令

如果需要从 Git Bash 推到 `sora2`：

```bash
cd /e/kaggle-nvidia
git status
git branch --show-current
git remote -v
git push -u origin sora2
```

如果 HTTPS 凭证缺失，可以先登录：

```bash
gh auth login -h github.com -p https -w
git push -u origin sora2
```
