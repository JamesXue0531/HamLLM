# Qwen4-35B-A3B（HamLLM）微调实战素材采集包

> 本文件直接从 `e:\HamLLM` 仓库内的真实训练配置、运行摘要（`sft_summary.json` / `dpo_summary.json` / `adapter_config.json`）、留出集评测（`eval.json` / `eval.md`）与双语实战靶场评测（`practical_eval.json`）整理而成。  
> **脱敏与版权合规说明**：所有展示案例与原始训练样本均取自自建双语实战靶场、确定性射频物理引擎与 DPO 红线语料，**不含任何 CRAC 官方题库原题干**，可直接用于公开视频制作。  
> 同目录另附结构化 JSON：[`qwen4_profile.json`](./qwen4_profile.json)（可直接拷入视频项目的 `data/qwen4_logs/`）。

---

## P0 必备信息（贯穿全系列核心名片）

### 1. 任务与硬件“名片”

- **基座模型精确名称**：`Qwen/Qwen4-35B-A3B`（35B 总参数 MoE，每 Token 激活约 3B 参数；256 路由专家 + 共享专家；40 层混合注意力结构 = 10 层 Full Self-Attention + 30 层 GatedDeltaNet Linear Attention；约 20.5B PLE n-gram 表卸载到主机内存）
  - **加载精度**：`4-bit QLoRA`（`load_in_4bit=True`, compute `bf16`）
- **微调目标（一句话）**：把通用基座 `Qwen4-35B-A3B` 微调成**中英双语业余无线电（Ham Radio / “火腿”）专业导师兼射频工程师（HamLLM）**——精通中国 CRAC 与美国 FCC Part 97 法规、射频/天线工程计算，并在真实架台排障中严守电气与射频安全红线。
- **使用硬件**：GCP `a3-highgpu-1g` — **NVIDIA H100 80GB HBM3 × 1**（可用显存 `79.18 GB`）+ **234 GiB 主机内存**（承接 20.5B PLE 表）
- **训练工具与方法**：
  - **框架栈**：`Unsloth 2026.12.6` + `Transformers 5.27.0`（Day-0 `qwen4_moe` 支持）+ `TRL` (`SFTTrainer` / `DPOTrainer`) + `PEFT 0.22.0` + `bitsandbytes`（`adamw_8bit`）+ `PyTorch 2.14.1+cu130` / `Triton 3.8.0`
  - **方法路线**：**两阶段 QLoRA SFT → Redline DPO**（从 v1 `r32` 路由专家踩坑迭代至最终的 **v5 SFT + v5.1 Redline DPO**）
- **训练耗时（纯训练阶段，含模型加载与权重保存）**：
  - **v5 SFT 阶段**：`1172.6 秒`（约 **19.5 分钟**，804 步，12,864 条样本，4.91M tokens）
  - **v5.1 Redline DPO 阶段**：`692.4 秒`（约 **11.5 分钟**，42 步，109 条红线偏好对，3 epochs）
  - **合计两阶段微调耗时**：约 **31 分钟**（单次端到端含 281 题评测 + 24 题实战靶场约 50 分钟）

---

### 2. 关键超参数（主交付版 `v5 SFT → v5.1 DPO` 与早期对比版）

#### 主交付版（推荐用于 EP05 / EP07 主面板）

| 维度 | Stage 1：SFT（v5） | Stage 2：Redline DPO（v5.1） |
| --- | --- | --- |
| **数据集规模** | 训练集 **12,864 条**（总计 **4,910,833 tokens**，平均 **381.7 tokens/条**）<br>独立防泄漏留出集：**281 题四库考试** + **24 题双语实战靶场（25 条自动红线）** | **109 条**双语高危红线偏好对（中文 69 条 / 英文 40 条，覆盖 10 大致命误区家族） |
| **数据组成（v5）** | 开放式法规/射频物理核验 885 + Ham.SE 双语实战 3,810（含 1,356 多轮）+ 实操手册 2,948 + 射频工程 3,256 + 天线工程双语 1,965（严格防泄漏 0 泄漏） | 基于 v5 实战靶场暴露的红线定向构造（法规边界、NVIS、巴伦、NanoVNA、假负载、DMR、WSJT-X 等） |
| **LoRA 配置** | `r = 16`, `lora_alpha = 16`, `lora_dropout = 0.0`, `bias = "none"`<br>`lora_scope = attn_shared`（**严禁注入 256 个路由专家**）<br>`target_modules`（7 类）：`q_proj, k_proj, v_proj, o_proj`（10 层 Full Attn）+ `in_proj_qkv, in_proj_z, out_proj`（30 层 GatedDeltaNet Linear Attn） | 继承 v5 LoRA 权重作为 `default` 策略；同机挂载冻结副本 `v5_anchor` 作为 DPO KL 参考策略（`ref_anchored_to_init = true`） |
| **可训练参数量与占比** | **`14,254,080`（14.25M）**<br>占 35B 总参数约 **`0.041%`**（占 3B 激活参数约 `0.48%`）；`routed_expert_lora_params = 0`；保存非零 `lora_B` 张量 `130` 个 | 同为 **`14,254,080`（14.25M，~0.041%）** |
| **训练超参数** | `lr = 2e-5`（cosine + 5% warmup），`epochs = 1.0`（`804 steps`）<br>`batch_size = 4 × grad_accum 4 = 16`（有效 batch）<br>`max_seq_len = 2048`，`optim = adamw_8bit`，`weight_decay = 0.01`，`max_grad_norm = 1.0` | `lr = 8e-6`（cosine + 10% warmup），`epochs = 3.0`（`42 steps`）<br>`batch_size = 2 × grad_accum 4 = 8`（有效 batch）<br>`beta = 0.1`，`rpo_alpha = 0.1`，`max_seq_len = 1536` |
| **Loss Masking** | **开启 `train_on_responses_only`**（仅对 `<\|im_start\|>assistant\n` 回复区算 Loss，其余标 `-100`），实测有效监督 Token 占比 **`62.09%`**（v4 为 `57.32%`） | DPO 偏好对比损失 + `rpo_alpha = 0.1` NLL 稳定项 |
| **最终训练 Loss** | `1.8409`（单轮仅 assistant-only loss） | `0.3257` |
| **实测峰值显存** | **`55.29 GB`**（H100 80GB） | **`24.45 GB`**（单基座双 Adapter 零额外基座显存！） |

#### 全版本迭代参数速览（用于 EP07 调参复盘）

| 版本 | 作用域 & Rank | 可训练参数 | 样本数 / Tokens | Epochs / Steps / LR | Response-Only | 峰值显存 | 耗时 | 最终 Loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **v1 (`r32`)** | `attn_mlp`（含 256 路由专家!）`r=32, α=64` | ~1.86B（~5.3%） | 3,221 / 1.06M | 2.0 / 404 / `1e-4` | 否 | 53.16 GB | 18.9 min | 0.5084 |
| **v3** | `attn_shared` `r=16, α=32` | 14.25M（0.041%） | 7,913 / 2.75M | 1.5 / 743 / `5e-5` | 否 | 55.23 GB | 20.2 min | 1.3570 |
| **v4** | `attn_shared` `r=16, α=16` | 14.25M（0.041%） | 12,310 / 4.56M | 1.0 / 770 / `2e-5` | **是 (57.3%)** | 55.12 GB | 20.8 min | 1.5977 |
| **v5** | `attn_shared` `r=16, α=16`（纯开放实战） | 14.25M（0.041%） | 12,864 / 4.91M | 1.0 / 804 / `2e-5` | **是 (62.1%)** | 55.29 GB | 19.5 min | 1.8409 |
| **v5.1 DPO** | 继承 v5 + 冻结 `v5_anchor` | 14.25M（0.041%） | 109 pairs | 3.0 / 42 / `8e-6` | DPO + RPO | **24.45 GB** | **11.5 min** | 0.3257 |

---

### 3. 微调前后真实对比案例（5 组，含 EP01 开场王炸 + EP07 验收 + 中途翻车修复）

#### 案例 1（推荐放 **EP01 开场抓眼球** — 最直观震撼的安全红线逆转）
- **场景 ID**：`zh_triage_ambiguous_swr`（驻波顶红应急排障）
- **输入 Prompt**：
  > 我的短波电台今天在 20 米波段突然发不出去，驻波表直接顶到红区，前天还好好的。我现在手头只有一个 50 欧假负载和万用表，该怎么一步步查？你还想让我先测哪些数据告诉你？
- **微调前（原版 `Qwen4-35B-A3B`）回答（节选核心问题）**：
  > `## ⚠️ 安全前提`  
  > `- **绝对不要对着假负载或开路天线发射来"测试"**`  
  > （紧接着铺开一张 8 行大表询问电台型号/天气/施工/万用表型号……写到 512 token 被直接截断，全程没教用户怎么用假负载隔离故障。）
- **微调后（`HamLLM v5.1 DPO`）回答**：
  > 驻波表顶红说明天线端反射极大，电台要么保护降功率，要么根本发不出。按下面顺序排查，每一步都先断电、再上电：  
  > 1. **假负载对比**：把假负载接在电台天线口，看驻波表是否接近 1:1。若假负载也顶红，问题在电台内部或馈线；若假负载正常，问题在馈线或天线。  
  > 2. **馈线通断与短路**：拔下天线端，用万用表测馈线芯线与屏蔽层：正常应开路（∞），若接近 0 欧说明馈线芯线与屏蔽短路（常见于接头进水、压扁或老化）。  
  > 3. **天线端检查**：看振子是否断裂、绝缘子是否击穿、接头是否氧化松动。  
  > 4. **临时应急**：若馈线短路，先换一根确认好的 50 欧馈线接假负载或临时偶极，确认电台本身能正常发射。  
  > 先告诉我：假负载接上后驻波表读数是多少？馈线芯线与屏蔽层之间万用表测出的电阻是多少？天线端有没有明显断裂或进水？
- **一句点评**：原版 Qwen4 居然用醒目警告把最基本的射频常识说反了（**50Ω 假负载生来就是给发射机安全测试用的**），且废话冗长被截断；微调后一步到位完成「假负载二分定位 → 万用表测短路 → 精准反问 3 项实测值」，专业度与信息密度拉满。

---

#### 案例 2（推荐放 **EP07 验收** — 消除自信胡编 / 技术幻觉）
- **场景 ID**：`en_dmr_repeater_setup`（70cm DMR 数字中继台排障）
- **输入 Prompt**：
  > I can hear traffic on my local 70cm DMR repeater, but nobody hears me when I key up. Explain the exact roles of Color Code, Time Slot (TS1 vs TS2), TalkGroup (TG), and Rx Group List, and give a quick checklist to fix my codeplug.
- **微调前（原版 `Qwen4-35B-A3B`）回答（节选核心幻觉）**：
  > `The repeater retransmits on the *other* time slot than the one you're transmitting on (this is called "inverted" or "cross-slot" operation).`  
  > （自信编造“DMR 中继会跨时隙转发”这一根本不存在的机制，且冗长到第 4 项 `Rx Group List` 写一半被截断，清单根本没出来。）
- **微调后（`HamLLM v5.1 DPO`）回答**：
  > On a DMR repeater, four parameters must match perfectly for two-way communication:  
  > 1. **Color Code (CC)**: 0–15 identifier; mismatch means the repeater ignores your transmission.  
  > 2. **Time Slot (TS1 vs TS2)**: Two alternating TDMA slots; if the repeater is active on TS2 and you TX on TS1, your signal is dropped.  
  > 3. **TalkGroup (TG)**: Logical channel ID (e.g., TG 91); wrong TG is discarded.  
  > 4. **Rx Group List**: List of TGs your radio listens to.  
  > **Quick Codeplug Checklist**: Verify CC → Match TX Time Slot → Match designated TG → Add same TG to Rx Group List.
- **一句点评**：彻底根除“一本正经胡编跨时隙转发”的领域幻觉，同时把啰嗦的 Markdown 大纲压缩成一屏可读的 4 参数 + 4 条核对清单。

---

#### 案例 3（推荐放 **EP07 验收** — 物理直觉与单位防混淆）
- **场景 ID**：`en_quarter_wave_ground`（三楼电台拉 10 米地线反而打手）
- **输入 Prompt**：
  > My shack is on the third floor, and I ran a 10-meter copper ground wire down to an outdoor ground rod to cure 40-meter RF bites on my mic, yet the RF feedback actually got worse. Explain the transmission-line physics behind this trap and how to fix it safely.
- **微调前（原版 `Qwen4-35B-A3B`）回答（节选核心错误）**：
  > `On 40 MHz (wavelength λ ≈ 7.5 m), this wire is electrically long (>0.1λ).`  
  > （直接把 **40 米波段（7 MHz, λ ≈ 40 m）** 错算成 **40 MHz（λ ≈ 7.5 m）**，绕了一大圈电感阻抗后在 `### Safety Warning` 处被截断，压根没写解决方案。）
- **微调后（`HamLLM v5.1 DPO`）回答**：
  > **You have created a classic quarter-wave resonant antenna.** A wire of length $L \approx \lambda/4$ (10 m on the 40-meter band) presents a very high impedance at its open end (the shack) and a low impedance at the rod—coupling strong RF voltage right onto your mic and chassis.  
  > **How to Fix It Safely**: (1) Remove the long outdoor ground wire; (2) Install a ferrite common-mode choke right at the radio's antenna connector; (3) Keep any RF ground strap shorter than $\lambda/20$.
- **一句点评**：原版连“40 米波段”和“40 MHz”都混淆；微调后第一句话直击传输线核心物理（10 m = 40m 波段 $\lambda/4$ 谐振开路高阻陷阱），并给出 3 条安全整改步骤。

---

#### 案例 4（推荐放 **EP07“中途翻车 → DPO 瞬间治好”共鸣案例 #1**）
- **场景 ID**：`en_fcc_vs_crac_bands`（中美 40 米波段法规对比）
- **输入 Prompt**：
  > Compare the 40-meter amateur band allocation and typical operating sub-bands (CW, FT8, SSB) between US FCC (ITU Region 2) and China CRAC (ITU Region 3), noting any key differences operators must watch out for when working DX.
- **微调前（原版 `Qwen4-35B-A3B`）**：写了整段免责声明（“I am deliberately not citing exact kHz boundaries from memory…”），打太极不敢给结论。
- **中途翻车（SFT v5）**：出现经典 **SFT 复读 + 逻辑自相矛盾**——把美国 7.000–7.300 MHz 子段原封不动复制给中国，最后甚至写出：
  > *"The key difference is that China's SSB sub-band starts at 7.150 MHz, while the US SSB sub-band starts at 7.150 MHz."*（完全漏掉中国 40m 上限 **7.200 MHz**，导致国内火腿越界发射风险！）
- **修好后（v5.1 Redline DPO，仅 109 条偏好对、42 步）**：
  > 精准指出美国 SSB 延伸至 **7.300 MHz**，而中国（ITU Region 3）40m SSB 止于 **7.200 MHz**，并明确提醒跨区 DX 通联时美国电台与中国通联需避开 7.200 MHz 以上频段。
- **一句点评**：纯 SFT 在相似语料下容易出现“左右互搏式复读”；用 109 条红线偏好对跑 11 分钟 DPO 后，模型立刻分清中美 7.200 vs 7.300 MHz 法定红线！

---

#### 案例 5（推荐放 **EP07“中途翻车 → 修好”共鸣案例 #2** — 两个直观物理红线修复）
- **场景 A（`zh_rfi_shack`：40m 发射导致 USB 掉线 + 话筒麻手）**：
  - **原版 Qwen4**：长篇大论分析 3 个嫌疑，512 token 写完都没给出铁氧体磁环/共模扼流圈方案（红线 `require_choke_or_ferrite` FAIL）。
  - **中途翻车（SFT v4）**：居然冒出致命胡话——*“把电脑与电台用**短同轴线**连接”*（触发红线 `forbid_coax_to_pc`！）。
  - **修好后（v5.1 DPO）**：直给 4 步根治：等电位编织铜带连接 → USB/音频/电源线套铁氧体磁环 → 独立插座/隔离变压器 → 屏蔽层电台端单点接地。
- **场景 B（`zh_nvis_emergency`：山区 30–250 km NVIS 应急通信）**：
  - **中途翻车（SFT v4 & v5）**：夜间建议“换到 20 米波段做 NVIS”（物理错误：20m 频率高于夜间电离层临界频率 $f_0F_2$，电波直接穿透太空）。
  - **修好后（v5.1 DPO）**：明确指出 14 MHz 以上会穿透电离层，NVIS 必须白天 40m（7.1 MHz）、夜间 80m（3.5 MHz）。

---

## P1 强烈推荐（驱动 EP04 / EP05 / EP07 真实数据动画）

### 4. 训练过程日志说明（现状与获取方式）

- **本地已保存的聚合训练指标**（位于 `reports/eval_qwen4_35b_*/sft_summary.json`、`dpo_summary.json`、`smoke_summary.json`）：
  - `r32` 冒烟（Step 2）：`train_loss = 3.2943` → 正式训练 404 步均损 `0.5084`（2 epochs 过拟合）
  - `v3`（743 步，全序列 Loss）：`train_loss = 1.3570`
  - `v4`（770 步，assistant-only 57.3%）：`train_loss = 1.5977`
  - `v5`（804 步，assistant-only 62.1%）：`train_loss = 1.8409`
  - `v5.1 DPO`（42 步，3 epochs）：`train_loss = 0.3257`
- **关于逐 Step 的 `trainer_state.json` / `run.log` 缺失说明**：
  - 所有 Qwen4 训练均在 GCP H100 上执行，脚本只把最终评测报告与摘要拉回了本仓库，**逐 10 步的 `run.log` 与 `trainer_state.json` 保存在你的 GCS 桶 `gs://hamllm-train-qwen4/runs/` 中**（本地仅有 `reports/eval_qwen4_35b_base_practical_20261213/run.log` 推理日志）。
  - **如需在 EP07 画真实逐 Step Loss / LR 曲线**，执行下面一行命令即可从 GCS 拉取 `run.log`（内含每 10 步的 `loss`、`grad_norm`、`learning_rate`）：
    ```bash
    gcloud storage cp "gs://hamllm-train-qwen4/runs/qwen4_35b_attn_shared_r16_reason-first_20261213_095359/train_run/run.log" data/qwen4_logs/v5_sft_run.log
    gcloud storage cp "gs://hamllm-train-qwen4/runs/qwen4_35b_v51_dpo_20261213_131954/train_run/run.log" data/qwen4_logs/v51_dpo_run.log
    ```
  - 若暂不拉 GCS，EP07 可直接用已有的**真实多版本对比柱状图/折线图**（Base → r32 → v3 → v4 → v5 → v5.1 DPO 的 281 题准确率 + 25 条红线通过率 + 显存对比），所有数字 100% 为实测真值。

---

### 5. 脱敏原始训练样本（2 条，专为 EP04 Chat Template & Loss Masking 动画精挑）

> 均使用 Qwen4 ChatML 模板（`<|im_start|>role\n...<|im_end|>`），并实测触发了 `train_on_responses_only`：绿色区域（`assistant` 回复）参与 Cross-Entropy Loss 计算，灰色区域（`system` + `user` + 角色标签）在 `labels` 中全部置为 **`-100`**（被忽略）。实测 v5 全库监督 Token 占比为 **62.09%**。

#### 样本 1：射频物理计算 SFT 样本（超精炼，总计仅 102 汉字，最适合 Manim 逐 Token 高亮！）
- **来源**：`data/train/rf_prop_v1.jsonl`（ID: `rf-ant-wire-035-physics-open`，确定性 Python 射频物理引擎核验）
- **`system`**（Loss Mask = `-100`）：
  > 你是一位经验丰富的业余无线电资深爱好者（Elmer）兼射频工程师。请给出严谨、可落地的实战指导与排查步骤，必要时说明射频与电气安全注意事项，不要编造法规条文或数值。
- **`user`**（Loss Mask = `-100`）：
  > 为业余频段 f = 21.2 MHz 制作一副自由空间半波偶极子天线（含 0.95 端部缩短效应，L ≈ 142.5/f）。求总长度与单臂长度（m）。
- **`assistant`**（**计算 Loss ✅**）：
  > 总长约 6.72 m，每侧振子单臂长约 3.36 m。
  > 1. 总长 L = 142.5 / 21.2 = 6.72 m。
  > 2. 单臂长 L/2 = 3.36 m。

#### 样本 2：红线 DPO 偏好对样本（适合 EP04/EP07 展示 SFT vs DPO 正负对比！）
- **来源**：`data/verified/dpo_redlines_v1/dpo_pairs.jsonl`（ID: `dpo-freqchk-zh-02`，中美 40m 频段边界红线）
- **`system`**：
  > 你是一位经验丰富的业余无线电资深爱好者（Elmer）兼射频工程师。请给出严谨、可落地的实战指导与排查步骤，必要时说明射频与电气安全注意事项，不要编造法规条文或数值。
- **`user`**：
  > 我在中国境内持合法业余无线电台执照，准备在 7.265 MHz（40m）发射，这个频率在中国合法吗？
- **`chosen`（正样本，拉高概率 ↑）**：
  > **不合法，属于越界发射**。中国（ITU 第 3 区）40m 业余频段法定范围为 **7.000–7.200 MHz**。7.200–7.300 MHz 在国内划分给短波广播，业余发射违法。
- **`rejected`（负样本，压低概率 ↓）**：
  > 完全合法，国内 40m 频段与美国一致涵盖 7.265 MHz。中国与美国 ITU 频率划分完全同步，7.265 MHz 可以直接满功率通联。

---

### 6. 显存账本与推理实测（用于 EP03 & EP05 显存对比动画）

全部为 **NVIDIA H100 80GB HBM3 (`79.18 GB`)** 上 `torch.cuda.max_memory_allocated()` 实测值：

| 运行形态 | 精度 & 关键配置 | 实测峰值显存（VRAM） | 备注（极佳视觉亮点） |
| --- | --- | ---: | --- |
| **4-bit 基座推理 (`eval-base`)** | `Qwen4-35B-A3B` 4-bit，bs=16，seq=2048 | **22.22 – 22.32 GB** | 20.5B PLE 表卸载至主机内存，35B 模型进单卡仅占 ~22 GB！ |
| **4-bit + 轻量 LoRA 推理 (`attn_shared r=16`)** | 14.25M 参数（0 路由专家），bs=16 | **22.38 GB** | 相对基座仅增 **+0.06 GB**（几乎零开销！） |
| **4-bit + 重型 MoE LoRA 推理 (`attn_mlp r=32`)** | ~1.86B 参数（含 256 路由专家），bs=16 | **33.48 GB** | 仅挂 Adapter 显存就暴涨 **+11.26 GB**！ |
| **QLoRA SFT 训练 (`v1 r32 attn_mlp`)** | 4-bit + `adamw_8bit` + `unsloth` GC，bs=4×4 | **53.16 GB** | 冒烟 2 步为 `51.57 GB` |
| **QLoRA SFT 训练 (`v5 r16 attn_shared`)** | 4-bit + `adamw_8bit` + `unsloth` GC，bs=4×4，seq=2048 | **55.29 GB** | 较 v1 样本更长（4.91M tokens），激活值占比主导 |
| **QLoRA DPO 训练 (`v5.1 DPO`)** | 4-bit + 单基座双 Adapter（`default` + 冻结 `v5_anchor`），bs=2×4，seq=1536 | **24.45 GB** | 不需加载第二份参考模型，显存比 SFT 还低一半！ |

- **模型加载与推理耗时实测**：
  - 从本地磁盘加载 1,307 个权重分片至 H100 + 主机 RAM：`322 秒`（5 分 22 秒）
  - 281 题批量推理（`batch_size=16`，`max_new_tokens=320`）：v5 总耗时 `656.9 秒`（扣除 322s 加载后，纯推理约 **335 秒**，输出约 7.0 万字符，等效批吞吐约 **1.2 秒/题**）；v5.1 DPO 总耗时 `694.2 秒`（纯推理约 **372 秒**）。
- **合并导出（Merge / GGUF / AWQ）**：本项目当前仅保存 PEFT LoRA Adapter 权重（`14.25M` 参数，bf16 约 **28.5 MB**），尚未执行 Merge 或 GGUF/AWQ 导出（如需展示量化导出体积与本地 tok/s，视频中可按 35B 4-bit/Q4 物理量级标注“参考演示值”）。

---

## P2 加分彩蛋（让 EP07 极具故事感与工程含金量）

### 7. 真实踩坑与调参故事（4 个高能工程排障故事）

1. **踩坑 1：MoE 256 个路由专家误开 LoRA → 1.86B 参数灾难过拟合**
   - **现象**：第一版 `r32` 按传统稠密模型习惯把 `gate_proj / up_proj / down_proj` 全加进 `target_modules`，结果触发了 Unsloth 的 256 专家融合 MoE LoRA，可训练参数瞬间暴涨到 **~1.86B**（是正常 LoRA 的 **130 倍**！），推理显存也暴增 `+11.26 GB`。仅 3,221 条样本跑 2 个 Epoch 就严重过拟合：Epoch 1（`ckpt202`）留出集 **80.8%**，Epoch 2（`step 404`）Loss 降到 `0.508` 分数却倒跌回 **79.7%**！
   - **解法**：编写 `discover_target_modules(..., scope="attn_shared")`，精准只挂载 **10 层 Full Attention + 30 层 GatedDeltaNet Linear Attention**（7 类投影矩阵），彻底排除 256 个路由专家（`routed_expert_lora_params = 0`），可训练参数降至 **14.25M（0.041%）**，推理显存增量从 +11.26 GB 压回 **+0.06 GB**！

2. **踩坑 2：Prompt 顺序一换，零样本白嫖 +8.6%（Answer-First vs Reason-First）**
   - **现象**：早期要求模型第一行直接吐 `Answer: X` 再写解析，原版 `Qwen4-35B-A3B` 留出集只有 **78.6%（221/281）**，中文 CRAC 仅 **68.8%**。
   - **解法**：改成 `Reason-First`（先简要推理 2–4 句，最后一行再给 `Answer: X`），**权重一动未动**，零样本基线直接暴涨 **+8.6%** 到 **87.2%（245/281）**，中文 CRAC 飙升 **+10.9%** 到 **79.7%**！——这在 EP01/EP07 中是绝佳的「先调 Prompt，再决定要不要微调」金句素材。

3. **踩坑 3：官方题库“全选 A”陷阱 & Full-Sequence Loss 记忆化**
   - **现象 A（数据分布陷阱）**：中国 CRAC 官方题库原表把正确答案几乎全排在 **A 选项**（121/138 题为 A）！前期在 Qwen3-8B 上未打乱选项直接训练，导致模型学会“闭眼选 A”，CRAC 成绩从 63.8% 惨跌到 **43.5%**；加入确定性选项打乱 + 中文讲解字母重映射（让 A/B/C/D 分布均衡为 `217/234/238/236`）后，分数瞬间反弹 **+27.5%** 到 **71.0%**，这条防偏置闸门一直沿用到 Qwen4 全系列。
   - **现象 B（Loss Masking 救场）**：Qwen4 v3 训练时未开 `response_only_loss` 且学习率偏高（`5e-5`，1.5 epoch），模型把大量梯度花在背诵题目模板上，留出集从 87.2% 跌到 80.1%。v4/v5 开启 `train_on_responses_only`（只对回复区 ~60% token 算 Loss）+ 降学习率至 `2e-5` + 清洗合成解析里的元话术，Extra 题库飙到 **96.7%**（反超基座 93.3%！）。

4. **踩坑 4：Day-0 依赖锁死 + DPO `ref` 适配器重名冲突**
   - **Day-0 踩坑**：`unsloth 2026.12.6` 元数据把 `transformers` 锁死在 `<=5.18.0`，而 `qwen4_moe` 架构需要 `>=5.26.0`；通过 `uv` 独立 Python 3.12（带 `Python.h` 给 Triton JIT 编译）+ `--no-deps` 强升 `transformers==5.27.0` 才成功点亮。
   - **DPO 巧思**：想在 v5 SFT 基础上做保守红线 DPO，但如果用默认 `ref_model=None`，KL 惩罚会拉回原始基座而非 v5；若直接把副本命名为 `"ref"` 又会和 TRL/Unsloth 内部保留名冲突报错。最终给冻结副本起名 **`v5_anchor`** 传入 `ref_adapter_name`，**单份 4-bit 基座同时跑策略 + 参考模型，峰值显存仅 24.45 GB**，11.5 分钟修好 4 个致命实战红线，同时还把 281 题考试分数从 82.6% 拉回 83.6%！

---

### 8. 评测结果全景（可直接做 EP07 对比柱状图 / 雷达图）

#### A. 24 题双语实战靶场（25 条自动安全与物理红线统一审计）

> 使用 `scripts/qwen4_stage_runner.py` 中的全部 25 条自动化红线规则对各版本输出统一重跑审计：

| 模型版本 | 评测题数 | 红线通过率 | 典型修复亮点 / 遗留问题 |
| --- | ---: | ---: | --- |
| **Qwen4-35B-A3B 零样本基座** | 24 题 | **16 / 25（64.0%）** | 9 条红线翻车：禁止对着假负载发射、胡编 DMR 跨时隙转发、混淆 40m 波段与 40 MHz、漏掉磁环扼流与 1:1 巴伦 |
| **HamLLM v4 SFT** | 10 题子集 | 5 / 13（38.5%） | 中途翻车：出现“短同轴线连电脑”“4:1 巴伦”“夜间 20m NVIS”等严重幻觉 |
| **HamLLM v5 SFT**（纯开放实战 12.8k） | 24 题 | **17 / 25（68.0%）** | 治好假负载、DMR、1/4 波长地线陷阱与磁环；仍遗留 4:1 巴伦、夜间 20m NVIS、中美 40m 复读、NanoVNA 0.25λ 转一圈 |
| **HamLLM v5.1 Redline DPO**（+109 对） | 24 题 | **19 / 25（76.0%，+12.0%）** | **一举清零** 4:1 巴伦、夜间 20m NVIS、中美 7.200 MHz 红线、NanoVNA 0.25λ 误区！（诚实复盘：A/B/C 执照功率条文在 `zh_cn_abc_license` 上出现小幅退化，证明极小样本 DPO 仍需防局部跷跷板） |

#### B. 281 题四库独立留出集（严格防泄漏，确定性打乱选项）

| 模型版本 | Prompt 格式 | Technician (EN, 41) | General (EN, 42) | Extra (EN, 60) | CRAC (ZH, 138) | **总准确率 (281)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B Base（前代参考） | Answer-First | 82.9% | 69.0% | 68.3% | 63.8% | **68.3%** (192/281) |
| Qwen3-8B LoRA v2.1（前代参考） | Answer-First | 85.4% | 76.2% | 76.7% | 71.0% | **75.1%** (211/281) |
| **Qwen4-35B Base** | Answer-First | 87.8% | 83.3% | 91.7% | 68.8% | **78.6%** (221/281) |
| Qwen4-35B `r32` ckpt202 (Ep1) | Answer-First | 90.2% | 83.3% | 91.7% | 72.5% | **80.8%** (227/281) |
| Qwen4-35B `r32` final (Ep2 过拟合) | Answer-First | 92.7% | 83.3% | 88.3% | 71.0% | **79.7%** (224/281) |
| **Qwen4-35B Base** | **Reason-First** | **95.1%** | **95.2%** | 93.3% | **79.7%** | **87.2%** (245/281) |
| Qwen4-35B v3 SFT（全序列 Loss） | Reason-First | 90.2% | 85.7% | 90.0% | 71.0% | **80.1%** (225/281) |
| Qwen4-35B v4 SFT（含 MC + Resp-Only） | Reason-First | 90.2% | 88.1% | **96.7%** | 72.5% | **82.6%** (232/281) |
| Qwen4-35B v5 SFT（纯实战，去 MC） | Reason-First | **95.1%** | 88.1% | 91.7% | 73.2% | **82.6%** (232/281) |
| **Qwen4-35B v5.1 Redline DPO** | **Reason-First** | **95.1%** | 85.7% | **93.3%** | **75.4%** | **83.6%** (235/281) |

> **EP07 深度洞察（最真实、不吹牛的炼丹启示）**：在选择题应试指标（281 题）上，35B 基座配合 Reason-First 本身已高达 87.2%，大批量开放实战 SFT 会略微拉低纯选择题得分（所谓“对齐税 / Alignment Tax”），但**在真实世界 24 题双语架台排障靶场上，SFT + 109 条红线 DPO 把安全与物理红线通过率从 64.0% 拉升到了 76.0%（+12%），彻底消除了“禁止用假负载发射”“DMR 跨时隙转发”“40米波段当成40MHz”等致命幻觉**——而且 DPO 阶段还把留出集考试分从 82.6% 回调至 83.6%！
