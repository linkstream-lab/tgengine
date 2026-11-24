# TGEngine 动态图基础模型设计

> Status: 设计阶段（2026-06-28 起草，2026-06-30 基于 2026 文献深读修正）
> 目标: 跨域动态图基础模型，参数量 100M，4×3090 预训练，下游 zero-shot / few-shot 适配多任务

## 研究 TODO · 框架完善后验证

- [ ] 在连续时间事件流上检验 Mamba 能否用有限的节点记忆支持长程预测和跨图迁移。按时间戳分组，先用两端的历史状态预测，再写入当前事件。定义同刻多个写入的聚合方式，并明确跨片段的状态与梯度边界。节点记忆的总空间随活跃节点数增长。
- [ ] 对照相同数据和负例协议下的滑窗 DyGMamba、节点记忆模型和关闭持久状态的消融。在整图留出的域上测零样本与少样本质量，同时报告每个活跃节点的状态字节数、有效预测数每秒及达到相同验证质量的时间。先用小模型验证假设，再决定预训练规模。[MemT-1.0 技术报告](https://arxiv.org/abs/2610.26825) · [DyGMamba](https://arxiv.org/abs/2408.04713)

## 定位

**不是** task-specific 模型（DyGFormer/TGN 那种单图单任务）。
**不是** DyG-Mamba 的复刻（它是单图 task-specific，把图退化为序列，丢拓扑）。

**是**：跨域预训练的动态图基础模型——在多域图上预训练，迁移到未见域做 zero-shot 或少量微调。类比 LLM 之于 NLP，但输入是动态图事件流。

项目两条腿：
1. **高效训练/eval 框架**（TGEngine 本身，GatherSpec + fused pipeline + CUDA kernels）
2. **自研动态图基础模型**（本文档设计）

## 核心问题诊断（来自 TGPM, ICML 2026）

现有 CTDG 方法有三个根本性假设缺陷，直接阻碍学到可迁移的演化模式。我们的设计必须正面解决：

1. **静态邻居语义假设**：一跳邻居 + 时间编码压缩了非平稳的邻居语义。→ 用 interaction patch / 多跳结构缓解
2. **短期依赖假设**：最近邻居不足以刻画节点状态，限制了长期依赖捕获。→ Mamba SSM 的线性复杂度天然支持长序列
3. **回顾性时间建模假设**：时间只作辅助标注（衰减/attention），不是显式建模目标。→ **NTP 任务**直接预测未来时间

## 核心设计原则

动态图输入是**两条信息流**，不能简化为单一序列：
- **时序流**：事件序列 + 不规则时间间隔（burst、周期、趋势）
- **图结构流**：**时序**结构特征（recent degree / PA / Δt 统计），**不用静态全局 centrality/community**（K 邻居 buffer 算不出来），**不用 co-occurrence**（二部图失效）

模型要让两条流**深度交互**，不是简单拼接。时序流走 Mamba SSM 主干（线性复杂度适合长序列），图结构流通过 cross-attention 调制时序状态。

## 参数预算（100M）

| 组件 | 参数量 | 占比 | 说明 |
|------|--------|------|------|
| 输入嵌入（edge feat + 结构特征 + time RoPE） | ~10M | 10% | edge proj + 结构特征 proj + rotary time，**不用 node ID**（domain-specific） |
| Mamba 主干（12 层 × d=1024） | ~70M | 70% | 事件序列建模，A(Δt) 时间感知 |
| Graph Cross-Attention（3 层，每 4 层 Mamba 插 1 层） | ~12M | 12% | 结构特征调制 SSM 状态 |
| 预训练头（MTM decoder + NTP head + LP head） | ~5M | 5% | 多任务预训练头 |
| MoE 路由（跨域专家） | ~3M | 3% | 不同专家处理不同图类型 |
| **合计** | **~100M** | | |

## 架构

```
Input: (src, dst, t, edge_feat) + K neighbors per node
  │
  ├── 时序流（domain-agnostic token）
  │   edge_feat proj + 时序结构特征(recent_degree/PA/Δt-stats/novelty) → token
  │   time-RoPE(Δt) 注入 token
  │   → Mamba block ×4  (A(Δt) 时间感知 SSM)
  │
  ├── 图结构流
  │   时序结构特征: recent_degree + preferential_attachment + Δt 统计
  │   （不用静态 centrality/community——K 邻居算不出来）
  │   （不用 co-occurrence——二部图 AUC=0.5）
  │
  ├── Graph Cross-Attention
  │   Q = Mamba hidden state (时序)
  │   K,V = 时序结构特征 tokens (图结构)
  │   → 调制后的 hidden state
  │
  ├── Mamba block ×4  (继续时序建模，已融合图信息)
  │
  ├── [重复 GCA + Mamba ×4 共 3 轮]
  │
  ├── MoE 路由: router 基于图统计(密度/重复率/二部性)选专家
  │
  └── 预训练头 (分阶段)
      Phase 2a: MTM (block-wise, EMA) + NTP (纯自监督)
      Phase 2b: + Link Prediction BCE (对齐 eval)
```

## 三个核心技术（落地细节）

### 1. 时间 Rotary Encoding（替换 Time2Vec）

**依据**：Hawkes 过程 log-likelihood 只依赖 Δt（平移不变），rotary 天然编码相对时间差。RoTHP (BDMA 2025) 证明 rotary 是事件流时间编码的理论最优。TGPM (ICML 2026) 也用可训练频率的正弦时间编码，思路一致。

**实现**：
- 每个邻居事件，$\Delta t = t_{\text{now}} - t_{\text{neighbor}}$，log-scale 后作为旋转角度
- 旋转注入 Mamba input projection（不单独占通道，和 edge feat 融合）
- 结构特征（degree/centrality）走另一组维度

**改动**：`nn/time_encoder.py` 新增 `RotaryTimeEncoder`，~80 行。替换 `FixedCosineTimeEncoder`。

### 2. 不规则时间间隔作为 SSM 控制信号

**依据**：DyG-Mamba (NeurIPS 2025) 的核心创新——Ebbinghaus 遗忘曲线启发，长 Δt 加强遗忘。标准 Mamba 的 A 是固定离散步，不适配事件流不规则间隔。

**实现**：
- A 参数化：$A(\Delta t) = \exp\!\big(-\text{softplus}(\Delta t) \cdot A_{\text{base}}\big)$
- mamba-ssm 库的 `dt` 参数已支持 input-dependent，传 Δt 即可
- 额外加 DyG-Mamba 的 "review cycle"（选择性回顾历史关键事件）

**改动**：自定义 MambaBlock，override SSM 的 A 计算，~120 行。

### 3. 三任务生成式预训练（核心创新，来自 TGPM + Chronos + GraphMAE）

**依据**：TGPM (ICML 2026) 证明 MTM + NTP 双任务在 CTDG 跨域迁移上大幅领先（average rank 1.0）。NTP 直接解决"回顾性时间建模"缺陷，对齐 Hawkes 过程。GraphMAE (KDD 2022) 的 scaled cosine error 比 MSE 稳定。

**BCE 的 trade-off**（TGPM vs 主流 CTDG）：
- TGPM 是**纯自监督**（MTM+NTP），刻意不用 LP BCE——认为任务监督会"过拟合短期相关性，阻碍可迁移模式"
- 但 MiNT (NeurIPS 2025) / DDGPrompt (CIKM 2025) 用标准 LP BCE 预训练也成功实现跨域迁移
- **我们的决策**：参考 LLM pretrain→finetune 范式，**分阶段**——先纯自监督学通用模式，再加 BCE 对齐 eval。避免 BCE 从一开始就主导表示学习。

**三个任务的 loss**：

#### Task 1: Link Prediction BCE（主信号，直接对齐 eval，Phase 2b 加入）

$$\mathcal{L}_{\text{link}} = -\frac{1}{B} \sum_{i=1}^{B} \left[ \log \sigma\!\big(f_\theta(\mathbf{s}_i, \mathbf{d}_i)\big) + \log \sigma\!\big(1 - f_\theta(\mathbf{s}_i, \mathbf{n}_i)\big) \right]$$

- $\mathbf{s}_i, \mathbf{d}_i, \mathbf{n}_i$ 分别是 src、dst、neg 的表示
- 强二元监督信号，但可能偏向 LP 任务——故放在自监督之后

#### Task 2: Masked Token Modeling — 学"什么演化"（来自 TGPM，Phase 2a）

**Block-wise masking**（不是随机单 token）——block size $b$ 控制模型被迫推理的最小时间跨度：

$$\mathcal{L}_{\text{MTM}} = \frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \left\| \mathbf{r}_i - \hat{\mathbf{p}}_i \right\|^2$$

- $\mathcal{M}$ 为连续 token block 的 mask 集合
- $\hat{\mathbf{p}}_i = f_{\text{EMA}}(\cdot)$ 为 **EMA encoder** 生成的稳定重建目标（防 representation collapse，类似 BYOL/BEiT）
- $\mathbf{r}_i$ 为 SimMIM 式重建输出
- **关键**：block size 是多尺度时间依赖的超参——TGPM 证明这是信息论必要条件

#### Task 3: Next Time Prediction — 学"何时演化"（来自 TGPM，Phase 2a）

$$\mathcal{L}_{\text{NTP}} = \frac{1}{m-1} \sum_{i=1}^{m-1} \left\| f_{\text{NTP}}(\mathbf{p}'_i) - \mathbf{t}_{i+1} \right\|$$

- $f_{\text{NTP}}$ 为两层 MLP head
- $\mathbf{p}'_i$ 为 Mamba encoder 输出的 contextualized embedding
- $\mathbf{t}_{i+1}$ 为下一个交互的**时间间隔编码向量**（正弦/RoPE 编码，不是原始时间值）
- 自回归分解：$p(\mathbf{t}_1, \dots, \mathbf{t}_m) = \prod_{i=1}^m p(\mathbf{t}_i \mid \mathbf{t}_{<i}, \bar{\mathbf{p}}_{<i})$
- **为什么重要**：迫使模型编码演化时间粒度（典型间隔）+ 频率信号（交互频率），把不同演化模式关联到不同时间节奏。直接对齐 Hawkes 强度函数。

**分阶段 loss 调度**：
- Phase 2a（纯自监督）：$\mathcal{L} = \beta \cdot \mathcal{L}_{\text{MTM}} + \gamma \cdot \mathcal{L}_{\text{NTP}}$（学通用模式）
- Phase 2b（加 BCE）：$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{link}} + \beta \cdot \mathcal{L}_{\text{MTM}} + \gamma \cdot \mathcal{L}_{\text{NTP}}$（对齐 eval）

**改动**：新增 `pretraining` 模块，engine 支持三任务联合 + 分阶段调度，~200 行。

## 跨域处理：Structure + MoE（来自 OOD 综述 + AnyGraph + Scalable LP）

### Domain-agnostic 输入特征（不用 node ID）

**关键约束**：我们的 K 邻居 ring buffer 只存最近 K 个交互，**没有全图拓扑**。因此：
- ❌ 全局 centrality / community 算不出来（Universal GFM 的静态特征不适用 CTDG）
- ❌ co-occurrence 在二部图上恒为 0（数据分析 AUC=0.5）
- ✅ 只用 **时序局部**结构特征——从 K 邻居 buffer 在 query time $t$ 现算

**单节点时序特征**（从 src/dst 自己的 K 邻居 buffer）：

| 特征 | 计算 | 含义 |
|------|------|------|
| `recent_degree` | `mask.sum(dim=1)` | 时序度（≤K），近期活跃度 |
| `activity_rate` | `recent_degree / (t - t_oldest)` | 单位时间交互率 |
| `Δt_mean / Δt_var` | `diff(timestamps)` 统计 | 时序规律性 / 突发性 |
| `novelty_ratio` | `unique(neighbor_ids) / recent_degree` | 新邻居占比 |
| `recency_last` | `t - timestamps[newest]` | 距上次交互时间 |

**配对时序特征**（src-dst 之间，二部图同构图都有效）：

| 特征 | 计算 | 二部图有效 |
|------|------|-----------|
| `pair_history_count` | dst 在 src 邻居 buffer 出现次数 | ✅ |
| `pair_recency` | 距上次 src-dst 交互时间 | ✅ |
| `preferential_attachment` | `recent_degree(src) × recent_degree(dst)` | ✅ **关键** |
| `co_neighbor_count` | 共同邻居（已有 CUDA kernel）| ❌ 二部图恒 0 |

**输入 token**：

$$\text{token} = \text{edge\_feat\_proj}(\mathbf{e}) + \text{RoPE}(\Delta t) + \text{struct\_proj}(\text{recent\_degree}, \text{PA}, \Delta t\text{-stats}, \text{novelty}, \text{recency})$$

- **不用 node ID**（domain-specific，跨域不迁移）
- **不用静态全局 centrality/community**（K 邻居算不出来）
- **不用 co-occurrence**（二部图失效）
- `preferential_attachment` 是二部图+同构图通用的关键 LP 启发式，$O(1)$ 可算

### MoE 路由（处理域层 negative transfer）

OOD 综述 (2026) 明确推荐 MoE 处理域层 OOD。Scalable LP (KDD 2025) 用"冻结 expert + 只学 router assignment"实现 10000x 高效适配。

$$\mathbf{y} = \sum_{k=1}^{K} g_\phi(\mathbf{x})_k \cdot \text{Expert}_k(\mathbf{x}), \quad g_\phi(\mathbf{x}) = \text{TopK}\!\big(\text{softmax}(W\mathbf{x})\big)$$

- Router 基于图统计特征（密度、重复率、二部性）路由
- Expert 1: 密集图专家（reddit/lastfm/enron）
- Expert 2: 稀疏图专家（BitcoinAlpha/uci）
- Expert 3: 二部图专家（wikipedia/mooc）
- 下游适配：冻结 expert，只学 router assignment

### 训练协议（来自 MiNT, NeurIPS 2025）

- **Order shuffling**：每 epoch shuffle 数据集顺序
- **Context switching**：切图时重置模型状态（Mamba hidden state / graph CSR buffer）
- **State reset**：防止跨域状态泄漏

## 时间突发性警示（来自 TGPM 的重要限制）

TGPM 实验发现：**高突发性数据集预训练收益小甚至有害**。

| 数据集 | Δt median | 突发性 | 预训练预期 |
|--------|-----------|--------|-----------|
| reddit | 3.2 | 高 | ⚠️ 收益有限 |
| mooc | 4.0 | 高 | ⚠️ 收益有限 |
| uci | 31.0 | 中 | ✅ 有效 |
| wikipedia | 16.0 | 中 | ✅ 有效 |
| lastfm | 82.0 | 低 | ✅ 有效 |
| enron | 1080.0 | 低 | ✅ 有效 |
| BitcoinAlpha | 86400.0 | 低 | ✅ 有效 |

**数据混合策略**：
- Phase 1 先在低突发性数据集（enron/BitcoinAlpha/lastfm）上验证预训练有效性
- 高突发性数据集（reddit/mooc）降低预训练权重或作为 hold-out 测试
- 考虑按突发性分组训练不同 MoE expert

## 训练计划

| 阶段 | 数据 | 目标 | 硬件 |
|------|------|------|------|
| 预训练 Phase 1 | 2-3 低突发性数据集混合 | 纯 link prediction BCE + MiNT 协议（baseline，验证多域训练有效） | 4×3090 DDP |
| 预训练 Phase 2a | 同上 | 纯自监督 MTM + NTP（TGPM 路线，学通用模式） | 4×3090 DDP |
| 预训练 Phase 2b | 同上 | Phase 2a checkpoint + 加 LP BCE 微调（对齐 eval） | 4×3090 DDP |
| 预训练 Phase 3 | + MoE 路由 + 全数据集 | 完整方案 | 4×3090 DDP |
| 评估 | zero-shot 迁移到未见域 | AP / MRR / Hits@K | 单卡 |
| 微调 | few-shot 适配目标域（冻结 expert，只学 router） | 下游任务指标 | 单卡 |

**Phase 1 vs Phase 2a 对比**：验证 TGPM 的核心论断——纯自监督（2a）是否比纯 BCE（1）跨域迁移更好。

## 与框架的协同

基础模型用框架的能力：
- **GatherSpec**：声明需要 neighbors + edge_feat + 结构特征，pipeline fused 准备
- **CUDA kernels**：`cuda_temporal_recent_k`（邻居采样）已就绪；结构特征（degree/centrality）预计算
- **MixedDataset**：跨域数据混合（balanced mixing 已实现）
- **多任务 head**：框架已支持 TaskHead 插件
- **DDP**：rank-0-only eval 修复已完成，支持多卡预训练

基础模型反哺框架：
- 时间 Rotary encoder 作为 `tgengine.nn` 新组件
- A(Δt) Mamba block 作为新 SequenceEncoder
- 三任务预训练（MTM + NTP + LP）作为 Engine 的新训练模式
- 结构特征计算（degree/centrality/community）作为 GatherSpec 新字段

## 待验证（优先级）

1. **RoTHP 时间编码**（最小改动）—— 替换 Time2Vec，uci/wikipedia 跑通看 AP
2. **A(Δt) SSM**（核心创新）—— 改 MambaBlock，对比固定 A 的 baseline
3. **NTP 任务单独验证**—— 加 NTP head，看是否提升时序建模（对比无 NTP）
4. **Phase 1: 多域 LP 预训练**—— 2-3 低突发性数据集混合，验证 zero-shot 迁移
5. **Phase 2: + MTM + NTP**—— 三任务联合，看自监督是否提升迁移
6. **Phase 3: + MoE + 全数据集**—— 完整方案，100M 参数 scaling

## 参考文献

### 2026 年（深读，见 `experiments/pretraining/2026_deep_read.md`）
- **TGPM** (ICML 2026, arXiv 2601.22454) — CTDG 自监督预训练，MTM + NTP 双任务，interaction patch tokenization
- **OOD Generalization in GFMs** (2026, arXiv 2601.21067, 清华) — 四层 OOD 挑战框架，推荐 MoE
- **Universal Graph FM** (2026, arXiv 2604.06391, Stanford) — 结构特征 prompts（degree/centrality/community）
- **CrossHGL** (2026, arXiv 2603.27685) — text-free 跨域异构图 FM，SVD + Tri-Prompt
- **DDGPrompt** (CIKM 2025, arXiv 2601.11954) — CTDG data-centric prompt tuning
- **SDG** (2026, arXiv 2601.23233) — CTDG 序列扩散模型
- **Scalable LP Pretraining** (KDD 2025, Meta, arXiv 2508.04645) — LP pairwise 预训练 + MoE + 冻结 expert

### 基础工作
- DyG-Mamba (NeurIPS 2025) — 不规则时间间隔作 SSM 控制信号
- RoTHP (BDMA 2025) — Hawkes 过程的 rotary 时间编码
- MiNT (NeurIPS 2025) — 多网络训练协议（shuffle + context switch）
- AnyGraph (2024) — MoE + SVD 特征统一化
- GraphMAE (KDD 2022) — scaled cosine error + re-mask decoding
- Chronos (2024) — 时序值量化 + next-token
- Moirai 2.0 (2025) — decoder-only + quantile loss + multi-token
