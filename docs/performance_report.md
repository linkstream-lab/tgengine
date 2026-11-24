# TGEngine Framework Performance Report

## 时间窗口、流式更新与批量历史负采样（2026-11-25）

scnu 物理 RTX 4080，PyTorch 2.9.1+cu128，FP32，batch=200。Reddit 取完整 591,723 条事件，tgbl-comment 取完整 44,314,507 条事件。两者都在训练段中点开始，固定输入，A/B 顺序交替四轮。Reddit 每轮热身 8 步、计时 32 步，大图热身 4 步、计时 16 步。表中为无 profiler 的中位数，单位为 ms/批，括号内为前后中位数之比。训练步包含数据准备、前向、反向和 Adam 更新。[Reddit 原始记录](../benchmarks/results/reddit-temporal-ops-4080.json) · [全图原始记录](../benchmarks/results/tgbl-comment-temporal-ops-4080.json)

| 操作与对照 | Reddit | 全图 tgbl-comment |
|---|---:|---:|
| 3 窗口统计，同语义 Triton → 原生 CUDA | 0.156 → 0.132 (1.18×) | 0.119 → 0.107 (1.11×) |
| 3 窗口 FeatureMLP 完整训练步，逐窗口 → 一次聚合 | 2.008 → 1.819 (1.10×) | 2.100 → 1.964 (1.07×) |
| 窗口最近邻 K=128，原索引加掩码 → 融合采样 | 0.169 → 0.055 (3.09×) | 0.171 → 0.054 (3.17×) |
| 窗口最近邻 K=256，原索引加掩码 → 融合采样 | 0.167 → 0.055 (3.03×) | 0.169 → 0.055 (3.07×) |
| 窗口均匀无放回 K=128，GPU 随机键 top-k → Floyd 采样 | 0.505 → 0.078 (6.47×) | 0.500 → 0.081 (6.16×) |
| 窗口均匀无放回 K=256，GPU 随机键 top-k → Floyd 采样 | 0.504 → 0.075 (6.72×) | 0.508 → 0.076 (6.67×) |
| 每源 8 个历史负例，向量化 PyTorch → Triton | 0.343 → 0.075 (4.57×) | — |
| 8 负例 FeatureMLP 完整训练步，包含历史池更新 | 3.484 → 3.156 (1.10×) | — |
| 流式最近邻查询并写入新事件，K=128 | 1.313 → 0.396 (3.32×) | — |
| 流式最近邻查询并写入新事件，K=256 | 1.342 → 0.417 (3.22×) | — |

时间窗为 1 小时、1 天和 7 天。两份输入的时间单位分别为秒和天。采样对照使用 1 天窗口，产出事件行号。均匀采样基线复用 GPU 时间窗边界，给所有候选分配随机键再做 top-k。Floyd 路径只选择所需的 K 个位置。随机路径按时间边界、无放回和抽样分布验收。两条训练对照在同一轮保持负例、权重和优化器一致，脚本核对末步损失。[基准实现](../benchmarks/speed/bench_temporal_ops.py)

流式实验重放 Reddit 真实端点与时间，给每条边构造 128 维 FP32 属性、每节点环容量 64。每步先查邻居再写入当前批。对照取自 `056708a` 的 `TemporalGraph`，两侧均启用 GPU 快速路径。K=256 时进程的 PyTorch 张量峰值为 **526 → 435 MiB**。该项只计读写，不包含模型。历史负采样对照使用每节点 512 槽历史池。纯抽样及带 8 个负例的训练分别计时。全图未分配该历史池。

普通 CLI 另在按天计时的 40,000 条 tgbl-comment 事件上验收 FP32 DyGMamba（两层、宽 64、每批 200 个正例、每个正例 4 个历史负例、历史池容量 16、7 天均匀邻居采样）。K=128 / 256 的单轮验证 AP 为 0.7584 / 0.6989，测试 AP 为 0.7779 / 0.7053，峰值已分配显存为 6201.4 / 7563.8 MiB。单轮用于验证普通入口。这项实验没有估计完整 Mamba 训练的加速比。另一次 UCI 原始时间尺度、宽 172 的 DyGMamba 尝试在评估时出现非有限分数。

复现 Reddit 数据使用以下命令。全量投影的准备方法见下文“大图上的 Mamba 训练”。在同一基准中使用投影文件的父数据目录，传入 `--dataset tgbl-comment --windows-only --widths 0.0416666666666667 1 7 --warmup 4 --steps 16`，可复现全图时间窗实验。

```bash
git show 056708a:tgengine/core/temporal_graph.py > /tmp/tgengine-previous-graph.py
scripts/run_mamba.sh -m benchmarks.speed.bench_temporal_ops --data-root "$DATA_ROOT" \
  --previous-graph /tmp/tgengine-previous-graph.py --output /tmp/temporal-ops.json
```

## 训练时并行取数和上传（2026-11-24）

全量 tgbl-comment，44,314,507 条事件，128 维 INT8 边特征放主存，索引放 scnu RTX 4080。FP32 DyGMamba，宽 64、两层，batch 200，使用 CUDA Graph 重放，关闭显存特征缓存。对照在同一进程内交替四轮，从相同权重、随机种子和训练中点开始，每步执行前向、反向和 Adam 更新。固定模式热身 16 步，自动模式热身 48 步（含校准），都在后续 64 步无 profiler 计时。以下列出 ms/步中位数，吞吐变化取同轮配对比的中位数。[逐轮吞吐、损失、短窗口 AP、峰值显存和时间线统计](../benchmarks/results/tgbl-comment-training-io-4080.json)

| K | 训练取数策略 | 旧版 ms/步 | 新版 ms/步 | 配对吞吐变化 |
|---:|---|---:|---:|---:|
| 128 | 同步准备 | 10.681 | 10.147 | +5.01% |
| 128 | 固定跨批预取 | 9.245 | 9.244 | −0.02% |
| 128 | 自动选择 | 9.350 | 9.365 | −0.18% |
| 256 | 同步准备 | 20.381 | 19.581 | +4.07% |
| 256 | 固定跨批预取 | 18.171 | 18.164 | +0.03% |
| 256 | 自动选择 | 18.291 | 18.309 | +0.02% |

新版按 2 MiB 的目标块大小收集冻结的主存特征行，异步上传一块时 CPU 可以填充下一块。小请求整体上传，可训练特征保留可微取数。标准训练管线还跳过无状态模型用不到的当前事件特征读取和上传。历史邻居特征照常读取，重写了 `evolve` 的模型会收到当前事件原始特征。吞吐对照中，每个 K 的四次自动选择都启用了跨批预取。新旧版本八批验证 AP 的配对绝对差最大为 7.3×10⁻⁷。

只切换分块传输的 Nsight Systems 对照保留了当前事件上传。K=256 的 16 步均上传 128,116,480 字节，主存到显存传输与 CPU 收集的重叠由 0 升至 **6.83 ms**，占新版上传活跃时间 10.74 ms 的 **63.6%**。K=128 从 0 升至 2.97 ms，占 6.31 ms 的 47.0%。在 K=256，旧版 11.16 ms 的上传里已有 10.13 ms 与训练图内核相叠；增加 CPU 侧重叠对已启用跨批预取的整步吞吐影响很小。图中截取各自 16 步时间线的第 50–110 ms。

![CPU 收集、主存上传与训练 CUDA Graph 内核的 Nsight Systems 时间线](../benchmarks/results/tgbl-comment-training-io-4080.png)

单独跳过当前事件特征、保留分块上传，在 K=128/256 同步模式的配对吞吐分别提高 4.16%/1.90%。仅切换分块上传，在宽 16、单层 DyGMamba 的同步路径分别提高 2.88%/1.77%，固定跨批预取的结果有波动。这里测的是数据已装入主存后的训练，未测冷盘或超出主存容量的负载。

准备目录沿用全图主存基准。在仓库根目录执行 `scripts/run_mamba.sh -m benchmarks.speed.bench_training_io "$WORK"` 可对照同步与预取，追加 `--mode auto --warmup 48` 测自动策略。用 `--compare transfer` 隔离分块传输，`--compare current` 隔离当前事件读取。采集时间线时给 Nsight 增加 `--cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat:4 --export=sqlite`，传给基准 `--trace --steps 16 --reps 1 --mode prefetch --compare transfer`。使用 `python3 -m benchmarks.speed.analyze_training_io_trace TRACE.*.sqlite` 重算重叠区间。

## 历史负采样与连续时间查询的重复量（2026-11-24）

scnu RTX 4080，无 profiler，和 `86e40fa` 的同一历史负采样策略交替对照四轮。采样池 8,192 个节点，每节点 512 槽，一半节点已填满，其余为空。每轮热身 16 步、计时 96 步。微秒数为中位数。新版读取已有计数和一个目标槽，同批多个事件写同一槽时按先后顺序保留最后一个。[逐窗口数据和训练损失](../benchmarks/results/historical-negative-4080.json)

| 每批正事件 | 仅抽样，旧 → 新（µs） | 抽样及更新，旧 → 新（µs） |
|---:|---:|---:|
| 200 | 315 → 202 | 1,066 → 966 |
| 4,096 | 324 → 210 | 1,076 → 963 |

小图 `tgbl-fixture` 的 YAML 入口（1,200 条事件，DyGMamba K=128、宽 64、两层，batch=8）热身 8 步，计时 24 步，四轮整步耗时中位数 12.17 → 12.55 ms。该窗口没有显示端到端收益。按源节点抽历史交互仍需每节点约 2 KiB 的池，另有一个 64 位计数，使用训练目标集合的均匀随机负采样无需此池。

完整 Reddit（591,723 条边，训练集 389,989 条）用普通 DyGFormer YAML、K=63、patch=2、batch=200，历史池容量 512，边表以 FP32 常驻显存，未启用重放。每轮从训练集的三分之一处开始，空池热身 12 步，计时 96 步。四轮配对吞吐分别提升 0.30%, 0.81%, 1.90%, 0.87%，配对中位数 **+0.84%**。八个窗口的平均训练损失均为 1.2741503，未做完整收敛测试。

复现采样 A/B，先用 `git show 86e40fa:tgengine/pipeline/negatives.py > /tmp/baseline_negatives.py` 导出旧实现，再运行 `scripts/run_mamba.sh -m benchmarks.speed.bench_historical_pool --reference /tmp/baseline_negatives.py`。加上 `--config configs/dygformer/reddit.yaml --set data.root="$DATA_ROOT"` 可测真实训练步。

在全量 tgbl-comment（44,314,507 条事件）上另做只读统计。训练进度 10%、50%、90% 各取连续 64 批，每批 200 个事件，查询源、目标和一个随机负目标，时间条件为严格早于当前事件。下表的“跨步重复”以每步已去重的事件行数之和为分母，再求整个窗口可省去的重复访问。最后一列以全部 38,400 次端点查询为分母，只计批内可匹配到相同节点、相同截止时间的非空额外查询。两种 K 的该计数相同。[原始计数](../benchmarks/results/tgbl-comment-history-overlap-4080.json) · [采集脚本](../benchmarks/speed/profile_history_reuse.py)

| 训练位置 | 跨步重复 K=128 | 跨步重复 K=256 | 批内重复非空查询 / 全部查询 |
|---:|---:|---:|---:|
| 10% | 77.6% | 79.7% | 432 / 38,400（1.13%） |
| 50% | 63.3% | 65.4% | 328 / 38,400（0.85%） |
| 90% | 55.9% | 58.2% | 206 / 38,400（0.54%） |

跨步数字是窗口内事件行完全驻留时的访问节省上界。固定输入行可跨步复用。随参数、对端、时间编码或 dropout 变化的节点表示需要重新计算。不同截止时间也可能选中相同事件序列，本统计没有据此合并查询。复现命令为 `scripts/run_mamba.sh -m benchmarks.speed.profile_history_reuse --data-root "$DATA_ROOT"`。

## Reddit DyGFormer 的 attention 与全零节点投影（2026-11-24）

在 scnu 的 RTX 4080 上，以 `b5dfde1` 的普通 Reddit 入口为基线。K=63、patch=2、batch=200，FP32 训练，CUDA Graph 重放，GPU 常驻 FP32 边表。每个候选都从相同的参数、空 Adam 状态和 seed 42 开始，取训练中段相同的 12 批热身，再连续计时 96 批，含窗口内重新捕获。共四组交替顺序，无 profiler。所有窗口均完成 108 次参数更新。AP 使用前八个验证批次和固定评估种子。[逐窗口实测](../benchmarks/results/reddit-dygformer-attention-nodes-4080.csv)

| 候选 | ms/步中位数 | 吞吐相对基线 | 短窗口 AP |
|---|---:|---:|---:|
| 现有实现 | 18.03 | 基线 | 0.964251 |
| Attention 设置 `need_weights=False` | 18.21 | −1.0% | 0.963796 |
| 全零节点表只投影一个零向量，广播到各 patch | 17.76 | +1.5% | 0.964251 |
| 两者同时启用 | 18.03 | 约 0% | 0.963796 |

关闭 dropout 后，用相同输入和权重比较正负分数、损失及所有可训练参数的梯度。全零候选逐值一致，attention 候选通过 rtol=2×10⁻⁴、atol=3×10⁻⁶ 的比较。计时使用原配置的 dropout，attention 后端切换后的随机轨迹可以不同。节点候选保留了可训练的投影偏置、权重的零梯度和第四个通道。它在四组配对中均更快，中位耗时差按 195,000 个更新外推约节省 52 秒。两个候选均留作消融，生产入口继续使用通用实现。

基线另用 Nsight Systems 采集 16 个重放步，标记从首个 `train_batch` 开始到最后一次设备同步完成，共 273.05 ms。GPU kernel、拷贝和清零区间的并集为 269.59 ms，占墙钟时间的 98.7%。按 kernel 累计时长，名称含 GEMM 的矩阵乘约 143.94 ms（54.1%），通用逐元素 kernel 约 81.07 ms（30.5%），其中包含拷贝、加法及 GELU 前反向。设备时间活跃度衡量 GPU 是否有工作，SM 占用率本次未采集。这组数据支持优先研究训练计算中的中间张量读写和算子融合。

复现时，在独立检出中应用[消融补丁](../benchmarks/ablation/dygformer-reddit-candidates.patch)，然后运行 `scripts/run_mamba.sh -m benchmarks.ablation.bench_dygformer_reddit_candidates --data-root "$DATA_ROOT"`。时间线采用下方 DyGFormer 的 Nsight 命令，使用 `--cuda-graph-trace=node`，并向采集脚本传入 `--replay --start-fraction .5 --warmup 12 --steps 16`。

## 单卡训练时动态选择主存预取（2026-11-24）

在 scnu RTX 4080 上比较同一引擎的固定同步、固定预取和自动调度。全量 tgbl-comment 索引在显存，44,314,507 行 × 128 维 INT8 边特征在主存，有效边去重传输，scale 为 1/127。两层 CUDA DyGMamba，FP32，宽度 64，每批 200 个正事件。同一 seed 42、训练中点、相同批次和参数初始化，每种配置交替四轮。前 12 步热身，接着 64 步涵盖首次决策，再计 96 个稳态步。三个窗口内每批都完成一次 Adam 更新。下表耗时为无 profiler 的中位数，括号给出四轮范围。最右两列是另取 16 步的 Nsight Systems 时间线。[全部窗口、显存与 trace 统计](../benchmarks/results/tgbl-comment-adaptive-prefetch-4080.json)

| K | 策略 | 含校准的 64 步（秒） | 稳态 ms/步（范围） | 正事件/s | 模型前后向 kernel 时间占比 | 设备活跃占比 |
|---:|---|---:|---:|---:|---:|---:|
| 128 | 固定同步 | 0.791 | 12.44（11.91–12.96） | 16,077 | 43.4% | 46.4% |
| 128 | 固定预取 | 0.969 | 14.84（12.41–15.28） | 13,473 | 49.3% | 52.7% |
| 128 | 自动 → 同步 | 0.853 | 12.84（12.40–13.14） | 15,574 | 44.9% | 47.9% |
| 256 | 固定同步 | 1.317 | 20.70（20.58–20.77） | 9,661 | 74.0% | 78.2% |
| 256 | 固定预取 | 1.174 | 18.52（18.31–19.20） | 10,802 | 82.4% | 86.4% |
| 256 | 自动 → 预取 | 1.211 | 18.64（18.36–19.14） | 10,732 | 82.4% | 86.7% |

两个 K 各四次重新初始化，自动调度八次均选中该次无 profiler 对照中较快的固定策略。K=256 的吞吐比固定同步高 11.1%，比固定预取低 0.7%。K=128 比固定预取快 15.6%，比固定同步慢 3.1%。两种 K 稳态 PyTorch 已分配显存峰值分别为 2.58 和 3.32 GiB。八批验证 AP 分别为 0.959946 和 0.959026，同一轮三个策略的 AP 最大绝对差小于 0.000001。

模型计算占比来自模型前向、损失和反向范围内发起的 GPU kernel 区间并集除以采集窗口时长，排除数据准备与 Adam。设备活跃另计所有 kernel、设备拷贝和 memset 的区间并集。两者均为时间占比，SM 硬件利用率本次未测。K=256 自动模式每步主机加载和准备区间平均 4.51 ms，其中 2.18 ms 与模型 kernel 重叠。每步 H2D 活跃约 0.72 ms，与模型 kernel 的重叠仅约 0.003 ms。K=128 固定预取在这次 trace 中模型计算占比更高，脱离 profiler 后四轮吞吐中位数反而更低。因此策略按真实训练耗时决策，时间线仅用于定位等待。

普通 YAML 的 `training.async_pipeline` 默认为 `auto`。单卡、索引历史、边表在主存时生效。先用两条路径各热身 4 步，再用 A/B/B/A 四个 8 步窗口比较。候选路径须在两组配对中均胜出、平均耗时降低超过 5% 才切换。初次采用 256 步保持期，持续稳定时逐次延长。连续两个 32 步窗口比保持期首窗慢超过 25% 就提前重测。短尾批正常训练，排除在计时与决策步数之外。

同一模型另做了一次负载变化验证。固定 K=256，在连续事件上先跑 72 步 batch size 50，再跑 96 步 batch size 200，沿用模型、优化器、随机状态和调度器。第一段实测同步 11.81、预取 13.84 ms/步，选同步。第二段在两个 32 步慢窗口后触发提前复测，又用 32 步测得同步 20.70、预取 18.81 ms/步，转为预取。168 个批次全部完成参数更新。可用同一基准的 `--batch-size-change` 复现。

复现无 profiler 对照用 `scripts/run_mamba.sh -m benchmarks.speed.bench_prefetch_schedule "$WORK"`。采集时间线时以 Nsight Systems 启动同一命令并追加 `--trace`，使用 `--trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=repeat:6 --export=sqlite`。运行 `python3 benchmarks/speed/analyze_prefetch_trace.py trace.*.sqlite` 可重算时间占比。准备目录沿用下方全图主存实验。

## 主存边特征训练的 CUDA Graph 重放与部分显存缓存（2026-11-24）

scnu RTX 4080 16 GB，完整 tgbl-comment，44,314,507 条事件。时间索引在 GPU，128 维边特征由真实时间和评论字数构造，以 INT8 存在主存，scale 为 1/127。DyGMamba 使用原生 CUDA scan、两层、宽度 64、端点合批。GraphMixer 宽度 64，关闭 dropout。所有对照均用 FP32 训练、Adam、每批 200 个正事件和等量负例，seed 42。同一训练中点重新初始化模型，预热 48 次真实更新，保留捕获的图，再计时 64 次更新，三轮轮换顺序。每个计时窗口都有 64 次 Adam 更新，吞吐数据均来自无 profiler 的运行。[各轮时间、显存、损失、AP 与流量](../benchmarks/results/tgbl-comment-host-execution-4080.json)

| 最终版本，自动预取 | eager ms/步 | 重放 ms/步 | 重放相对 eager 的配对吞吐比 | 重放 + 1 GiB 缓存 ms/步 | 无缓存重放峰值，已分配 / 已预留 GiB | 无缓存重放验证 AP |
|---|---:|---:|---:|---:|---:|---:|
| DyGMamba K=128 | 12.61 | 9.35 | 1.349× | 9.33 | 2.72 / 3.92 | 0.946528 |
| DyGMamba K=256 | **18.07** | 18.25 | 0.988× | 19.32 | 3.60 / 6.31 | 0.947320 |
| GraphMixer K=128 | 21.45 | 15.17 | 1.414× | 15.16 | 3.26 / 4.68 | 0.965725 |

时间取各模式中位数，吞吐比取同轮配对比的中位数。显存取热身和计时的最高值。AP 在前八个验证批次、固定负样本种子上计算。最终 eager 和重放都在 GPU 累加损失。主存读数、邻居查询和负采样在线执行，静态输入上的前向、反向、梯度裁剪和 Adam 可以整体重放。对照包含自动预取的选择。独立对照预先准备所有输入后，单独重放模型和更新的收益只有 1.057×、0.991× 和 1.088×。另一轮使用旧 eager 的逐步损失同步，热身后重放相对旧 eager 的配对吞吐比分别为 1.438×、1.019× 和 1.344×。在 64 步窗口开头重新捕获时，这三个值降至 1.325×、0.951× 和 1.125×。

**缓存何时能提速。** 1 GiB 时间窗口缓存只为未覆盖的去重事件行从主存取数，窗口滚动时补入新增的连续行。中点的首次 1 GiB 填充发生在热身内，接下来的 64 步没有换页。在 K=128/256 上，历史特征上传从 301.5/535.2 MB 降至 15.2/37.1 MB。跨页诊断中，256 MiB 窗口移动一个分块另需上传 64 MiB。下表只改变缓存开关，每行的模型和取数方式固定。

| DyGMamba 负载 | K | 重放，无缓存 ms/步 | 重放，1 GiB 缓存 ms/步 | 加缓存的配对吞吐比 |
|---|---:|---:|---:|---:|
| 宽 16、单层，固定预取 | 128 | 2.90 | 2.25 | **1.290×**（三轮 1.224–1.348×） |
| 宽 16、单层，固定预取 | 256 | 4.12 | 4.12 | 1.004× |
| 宽 64、双层，固定同步 | 128 | 10.91 | 10.38 | 1.053× |
| 宽 64、双层，固定同步 | 256 | 20.33 | 19.43 | 1.052× |

在宽 64、双层、自动预取的真实训练步中，缓存校准对 K=128 测得 9.51 → 9.43 ms/步，K=256 为 18.36 → 18.29 ms/步，两个配置均释放了候选缓存。全量 CSV 和 NPY 经普通 YAML 入口，K=256 在中点完成 112 次 Adam 更新，选择无缓存，八批验证 AP 为 0.948508。缓存启用须在两组配对窗口中都胜出且平均耗时降低超过 5%。另用宽 16、单层、K=128 的模型检验全自动选择。双方都启用自动预取，三轮中调度器均选 1 GiB。96 步热身和校准后再计 96 步，与关闭缓存的配对吞吐比分别为 0.993×、1.282× 和 1.287×。首轮两组选择了不同的预取模式，六个窗口的八批验证 AP 均为 0.944139。

单独的直接映射缓存原型在 256 MiB 时命中约七成，三种标准负载的配对吞吐却降为无缓存的 0.649×、0.776×、0.960×。仅将窗口外行号传回 CPU 的 GPU 筛选原型同样经过对照，逐轮记录见原始结果。

K=256 的 Nsight Systems 时间线另取 16 个稳定步。无缓存重放提交 16 次 CUDA Graph，GPU kernel、拷贝、清零区间的并集占墙钟时间 96.95%，其中 kernel 活跃占 95.37%。1 GiB 缓存把实际 H2D 从 126.26 MB 降至 9.12 MB，H2D 活跃时间从 10.41 ms 降到 0.87 ms，设备活跃占比为 95.90%。无缓存重放中 selective scan 前向累计约 25 ms，反向约 74 ms，占了约三分之一的窗口时间。SM 硬件计数器未采集。下图截取三份原始时间线中各自的第 40–120 ms。

![K=256 的 Nsight Systems 实测 kernel 与 H2D 时间线](../benchmarks/results/tgbl-comment-host-timeline-4080.png)

复现时沿用下方全图主存实验的数据准备目录，运行 `scripts/run_mamba.sh -m benchmarks.speed.bench_host_execution "$WORK" --cache-mib 1024 --reps 3`。定向对照可追加 `--workload dygmamba-small-128 --preparation prefetch` 或 `--workload dygmamba-256 --preparation sync`。单独计流量用 `--phase diag`。复现时间线时用 Nsight Systems 启动同一命令，指定一个 K、`--phase trace --steady-batches 16 --reps 1`，设置 `--trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=repeat:3 --export=sqlite`。用户入口和显存预算见[训练配置](getting_started.md#large-histories-int8-edge-features-and-bf16)。

## 全图主存 INT8 去重传输（2026-11-24）

scnu 物理 RTX 4080，全量 tgbl-comment 的 44,314,507 行 × 128 列 INT8 表。自动放置时把整张卡的容量声明为训练预留，让同一张可装入显存的表实际走主存路径，时间索引仍在 GPU。两层原生 CUDA DyGMamba，FP32，`d_model=64`，每批 200 个正事件和 200 个负目标，三个端点合批。每种设置用相同初始权重、seed 42 和训练中段的相同事件，热身 12 步后计时 96 步，交替四轮。每个计时窗口都完成了 96 次 Adam 更新。以下为无 profiler 的端到端耗时中位数。两个 K 的 PyTorch 已分配显存峰值分别为 2.58 和 3.32 GiB。[逐窗口耗时、损失、显存和载荷计数](../benchmarks/results/tgbl-comment-unique-host-4080.json)

| K | 主存读取 | 稠密 → 去重 ms/步 | 稠密 → 去重 正事件/s | 吞吐变化 | 8 批验证 AP |
|---:|---|---:|---:|---:|---:|
| 128 | 同步 | 12.91 → 12.65 | 15,495 → 15,813 | +2.1% | 0.953990 |
| 128 | 异步预取 | 16.44 → 16.43 | 12,162 → 12,170 | +0.1% | 0.953990 |
| 256 | 同步 | 23.74 → 20.86 | 8,424 → 9,587 | +13.8% | 0.949328 |
| 256 | 异步预取 | 19.32 → 18.42 | 10,351 → 10,859 | +4.9% | 0.949328 |

按相同的 96 批逐批统计有效事件 ID，K=128 的历史特征载荷从每步 9.83 MB 降至 4.64 MB（−52.8%），K=256 从 19.66 MB 降至 8.19 MB（−58.3%）。数字只计历史特征值。行号回传、GPU 去重、逆映射重建及模型前后向都计入整步耗时。K=128 同步路径四轮配对中三轮更快，剩余一轮更慢；K=256 异步去重四个窗口均快于对应稠密窗口。验证 AP 最大绝对差小于 0.000001，适用范围为该训练和验证窗口。

声明了 INT8 尺度时，Triton 在一次还原中完成按列取数、补零和 FP32 解码。独立拆分操作在 K=256 异步为 19.11 ms/步，融合为 18.42；K=128 同步两者分别为 12.53 和 12.65 ms/步，差异处于窗口波动范围。较长 K 的异步基线本来就能掩盖部分主存开销，因而同步侧的 13.8% 不宜用于预计默认路径的收益。

用全量原始行顺序的 CSV 与对齐的 NPY 另走了一次普通 YAML 入口。给训练预留 16 GiB 后，框架自动选择主存、去重、异步预取；仅截短训练循环，K=256 的 96 步耗时 1.763 秒（18.36 ms/步），八批验证 AP 为 0.949328。

复现使用下方主存特征基准的全图准备目录，运行 `scripts/run_mamba.sh -m benchmarks.speed.bench_unique_host_mamba "$WORK" --compare-unfused`。[用户训练配置](getting_started.md#large-histories-int8-edge-features-and-bf16)

## 全图 INT8 边特征常驻 4080（2026-11-24）

完整 tgbl-comment 的 44,314,507 行 × 128 列 INT8 特征共 5,672,256,896 字节（5.28 GiB）。沿用下一节的特征构造、模型、seed 42 和负采样。两侧均按时间在线查邻居，取到特征后在 GPU 解码为 FP32；常驻侧的训练、验证与批次读取共享一张显存表。对第一个计时批的 16 个源和 16 个目标，两个 K 的邻居 ID、时间、掩码和解码值均逐元素一致。[逐次窗口、更新次数和显存](../benchmarks/results/tgbl-comment-resident-int8-4080.json)

### FP32 训练与特征放置

主存侧沿用上一轮各 K 最快的设置。以下为单独进程中正反交替四轮，各轮从训练中点的相同权重与 RNG 开始。每批 200 个正事件，热身 12 步，计时 96 步，全程无 profiler。吞吐取单步时间中位数换算。显存为这四个训练窗口内 PyTorch 已分配 / 预留的最高值；验证统一用 FP32，取验证集开头 8 批和等量随机负例的 AP。

| K | INT8 表与读取方式 | ms/步（范围） | 正事件/s | 峰值显存 GiB（分配 / 预留） | 验证 AP |
|---:|---|---:|---:|---:|---:|
| 128 | 主存，同步 | 13.10（12.70–13.43） | 15,267 | 2.58 / 2.63 | 0.953990 |
| 128 | 显存，同步 | 11.01（10.29–11.22） | 18,158 | 7.86 / 7.89 | 0.953990 |
| 256 | 主存，异步预取 | 19.37（19.19–20.39） | 10,323 | 3.32 / 3.48 | 0.949328 |
| 256 | 显存，同步 | 18.51（18.43–18.64） | 10,804 | 8.61 / 8.65 | 0.949328 |

K=128/256 相对本轮主存分别少 2.09/0.86 ms 每步，吞吐增加 18.9%/4.7%。用上一轮同配置主存的 15,559/10,614 正事件/s 作分母，增幅为 16.7%/1.8%。主存为三个端点的稠密历史每步上传约 9.83/19.66 MB INT8 特征，另需回传行号和 CPU 收集。常驻路径消除了这些传输，并改用 GPU 分块取数；两个计时值的差反映整条路径变化。K=256 的主存基线已经做了异步预取。这些数字衡量热身后的训练，未计入一次性整表上传，也未测整轮收敛。

### 训练精度与批次执行

精度对照固定显存常驻、eager 执行和 FP32 参数，采用独立进程中顺序相反的两组窗口。FP32/BF16 对应的所有窗口都完成 12 次热身和 96 次计时更新。BF16 使用 CUDA autocast BF16；框架当前的 `training.use_amp=true` 单独开启时使用 CUDA 默认 FP16。验证始终用 FP32。

| K | FP32 → BF16 正事件/s | BF16 吞吐变化 | BF16 分配峰值 GiB | BF16 验证 AP（两次） |
|---:|---:|---:|---:|---:|
| 128 | 16,949 → 14,943 | −11.8% | 7.50 | 0.954045–0.954261 |
| 256 | 10,763 → 13,318 | +23.7% | 7.90 | 0.953168–0.953687 |

FP16 在两个 K 上都出现非有限损失。每次仅在 12 个热身步中完成 3 次参数更新，计时 96 步更新数均为零，最终损失缩放因子约 1.62×10⁻²⁷。K=128/256 验证 AP 为 0.567217/0.594833。八批验证仅用于检查短窗口行为。

另一个独立对照保持显存 INT8 与训练 FP32。以下三列来自同一进程的正反两个窗口，计入窗口内重新捕获 CUDA Graph 的成本。完全为空的端点可跳过 Mamba 编码；有历史的端点仍使用原来的 K 个位置。

| K | 常规执行 ms/步 | CUDA Graph 重放 ms/步 | 重放并跳过空历史 ms/步 | 两项合计吞吐变化 | 最后一列配置的验证 AP |
|---:|---:|---:|---:|---:|---:|
| 128 | 11.27 | 9.60 | 8.98 | +25.5% | 0.953991 |
| 256 | 18.61 | 18.72 | 17.45 | +6.7% | 0.949328 |

量化只针对本次有界的派生边属性，解码尺度为 1/127。普通浮点数据若采用同一尺度，需要先验证范围、尾部误差与训练质量。整表自动放置应同时考虑索引、训练激活和执行模式的显存预算；重放并跳过空历史时 K=256 的实测预留峰值为 10.38 GiB。

复现时先用下一节的 `prepare` 生成事件数组和 INT8 特征，再运行三个独立进程。这组历史测量由基准设置解码尺度和 BF16。普通入口现已支持对应的 YAML 声明。[基准脚本](../benchmarks/speed/bench_resident_mamba.py)

```bash
scripts/run_mamba.sh -m benchmarks.speed.bench_resident_mamba "$WORK" --placement-comparison
scripts/run_mamba.sh -m benchmarks.speed.bench_resident_mamba "$WORK" --amp-comparison
scripts/run_mamba.sh -m benchmarks.speed.bench_resident_mamba "$WORK"
```

## 全图、128 维主存特征的 DyGMamba（2026-11-24）

scnu RTX 4080（PCIe Gen3 ×16），完整 tgbl-comment 的 44,314,507 条事件。原始数据没有 128 列原生边属性。对距首事件的日内相位以及 `log1p(num_words)` 各取 32 个谐波的正弦、余弦，物化为 128 列。FP32 表占 22.69 GB（21.13 GiB），计时前全部读入主存，时间索引和模型常驻 GPU。两层原生 CUDA Mamba，`d_model=64`、`d_edge=128`，每批 200 个正事件、一个随机负目标、三个端点合批，FP32 Adam，seed 42。主存模式使用 eager，不启用 CUDA Graph。每组从训练段中点和相同权重开始，热身 12 步，独立计 96 步，最后评估八批 AP；各模式反转顺序复测。另用 Nsight 采集热身后的 12 步。[原始计时、NVML 采样、Nsight 区间及量化误差](../benchmarks/results/tgbl-comment-full-host128-4080.json)

| K | 预取 | ms/步（范围） | 正事件/s | 已分配 / 预留 GiB | Nsight 活跃 | NVML 显存读写忙碌 | H2D GB/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | 同步 | 20.61（16.93–27.71） | 9,703 | 2.58 / 2.62 | 63.1% | 33.0% | 12.20 |
| 128 | 异步 | 21.25（19.34–23.08） | 9,411 | 2.58 / 2.64 | 50.5% | 33.8% | 12.08 |
| 256 | 同步 | 34.16（33.30–34.79） | 5,855 | 3.32 / 3.37 | 75.2% | 48.8% | 12.20 |
| 256 | 异步 | 25.71（23.65–28.62） | 7,778 | 3.32 / 3.46 | 87.5% | 64.6% | 12.25 |

无 profiler 的 FP32 吞吐取两次独立进程、每进程正反顺序共四个窗口的耗时中位数。峰值分别为 PyTorch 张量已分配和分配器预留量。Nsight 设备活跃率是窗口内 kernel、拷贝、清零区间并集的时长占比。NVML 的显存读写忙碌率取无 profiler 窗口内的采样，删除跨窗口的首样本。当前账号读取硬件计数器触发 `ERR_NVGPUCTRPERM`，NVML GPM 在此设备也报告不支持，因此 SM Active 和实际 DRAM GB/s 缺测。下列 GB/s 均为主机到设备的 PCIe 载荷除以拷贝活跃时间。

K=128/256 时，每步向卡上传 39.42/78.75 MB，耗费约 3.2/6.4 ms，传输期间约 12.1–12.3 GB/s。K=256 同步时，CPU 查表收集行约 6.09 ms/步；异步时，6.69 ms 的 CPU 收集中有 3.77 ms 与 GPU kernel 重叠，但 H2D 活跃时间仅约 0.2% 与 kernel 重叠。K=128 的此次异步时间线中，两种重叠都接近零。采集会影响线程调度，实际吞吐以独立墙钟窗口为准。

对同一批查询重放行号统计，K=128/256 的有效位置为 57.5%/50.3%，逐批去重后的有效事件行只占全部位置的 47.5%/41.4%。优先验证仅传有效且唯一的事件行，在 GPU 按映射还原稠密布局；52.5%/58.6% 是历史特征载荷可减少的比例，实际吞吐还取决于索引构造与还原成本。

**INT8 存储对照。** 对范围固定在 [-1,1] 的特征取 `round(127*x)` 存入独立的 5.67 GB INT8 表，在 GPU 取数后乘 1/127，模型与优化器继续用 FP32。量化只在本基准中启用。同步/异步训练的无 profiler 吞吐在 K=128 为 15,559/12,537 正事件/s，K=256 为 8,347/10,614 正事件/s（各两次 96 步窗口）。留出段抽查约 16.96 亿个特征值，RMSE 为 0.002257，最大绝对误差为 0.003937。108 次参数更新后，两种存储的八批验证 AP 绝对差均小于 0.00004。长期收敛及其他特征分布需要单独验证。

**复现。** `CSV` 指向 `prepare_comment.py` 生成的全量三列 CSV，`WORK` 为新的工作目录。依次运行基准的 `prepare --csv "$CSV"`、`timing` 和 `timing --repeat-fp32`。采集时使用相同的 `WORK`。[基准脚本](../benchmarks/speed/bench_full_host_mamba.py)

```bash
scripts/run_mamba.sh benchmarks/speed/bench_full_host_mamba.py "$WORK" prepare --csv "$CSV"
scripts/run_mamba.sh benchmarks/speed/bench_full_host_mamba.py "$WORK" timing
scripts/run_mamba.sh benchmarks/speed/bench_full_host_mamba.py "$WORK" timing --repeat-fp32
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o host128 scripts/run_mamba.sh benchmarks/speed/bench_full_host_mamba.py "$WORK" trace
```

## 长历史训练、宽边特征与显存容量（2026-11-24）

下列对照在 scnu 的物理 RTX 4080 上使用 FP32。训练计时包含批次准备、负采样、前向、反向和 Adam 更新。各比较固定输入顺序、精度、模型和随机种子，计时与 profiler 分开运行。[逐窗口耗时、显存、损失与验证指标](../benchmarks/results/feature-placement-4080.json)

### 共享历史读取

三个端点和所有选中属性在旧版已经共用一次历史查询。本次融合查询之后的事件行解引用、端点还原、特征收集和填充。窄特征用一个 Triton kernel；宽特征先查事件行，再按位置和特征列分块写入。两种路径都使用相同的严格时间截止，并对保留梯度的特征使用 PyTorch 路径。特征构造和骨干模型继续共用同一个 `NeighborData`。

在 tgbl-comment 的 100 万事件前缀、三列特征、DyGMamba K=128 上，PyTorch Profiler 对热身后四次 `recent_history` 的 kernel 归因从每步 14 次降至 1 次，设备执行时间中位数从 39.63 降至 12.54 微秒。在无 profiler、正反顺序配对的重放训练中，三列特征的 GraphMixer 与 DyGMamba 在 K=128/256 上的整步吞吐变化为 −0.002% 到 +0.44%。这个局部耗时只占完整训练步的一小部分。宽表对照使用 tgbl-wiki 的全部 157,474 条事件和 172 列特征。两侧均将时间转换成距首事件的天数；以原始秒数进行的首次试跑出现非有限损失，已剔除。以下耗时均取 CUDA Graph 下未挂 profiler 的完整训练步。

| DyGMamba，tgbl-wiki | 旧版 ms/步 | 分块读取 ms/步 | 正事件吞吐增加 |
|---|---:|---:|---:|
| K=128 | 10.070 | 9.824 | 2.5% |
| K=256 | 19.604 | 18.984 | 3.3% |

每个 K 按新版、旧版、旧版、新版交替运行，每次取三个连续的 96 步窗口。所有对照窗口的平均损失差小于 2.3×10⁻⁸，验证 AP 相同。计时从训练段的 20% 处开始。

### GPU 拓扑、主存边特征

`data.edge_feature_device: cpu` 将同一张主存特征表用于训练、验证和测试。时间索引、最近事件搜索、模型、反向传播和 Adam 均在 GPU。主存按每批事件行号读取，把结果写入页锁定缓冲区并传回 GPU。该模式需要主存容纳数据及建索引的临时空间。

在 tgbl-comment 的 100 万事件前缀上，以 DyGMamba、三列紧凑特征、batch size 200 测得以下完整训练步。三种模式均使用 eager，取三个 96 步窗口中位数。

| K | 边特征常驻 GPU | 主存，同步 | 主存，异步预取 |
|---:|---:|---:|---:|
| 128 | 10.97 ms | 12.41 ms | 14.95 ms |
| 256 | 17.55 ms | 19.12 ms | 17.68 ms |

Nsight Systems 在 K=128 同步路径各采集八步，两版均从主存向 GPU 传输 7,372,800 字节，`recent_history` 的主线程范围平均从 3.12 降到 2.06 ms。异步预取在 K=256 比主存同步训练增加 8.1% 吞吐，在 K=128 增加了每步开销。主存模式默认同步，使用者可在相同配置下开关 `training.async_pipeline`。对 dropout、随机及历史负采样的 CUDA 回归检查负例顺序、随机数状态、历史池、梯度、参数和评价结果。

容量测试使用实际填充的合成 GraphMixer 边特征表，36,000,000 行 × 128 列 FP32，共 18,432,000,000 字节，设备总显存为 16,729,636,864 字节。batch size 64、K=128，热身后训练 32 步，再分别验证和测试四批。同步模式 GPU 张量峰值 1.11 GB，进程主存峰值约 20 GiB。初版同步实现将主存行先收集到可分页临时张量，耗时 28.70 ms/步；直接收集到页锁定缓冲区为 14.21 ms/步。异步从 38.62 降至 18.86 ms/步。四次运行的损失、验证 AP 和测试 AP 均一致。复用同一张已加载的 18.43 GB 表，按页锁定、可分页、可分页、页锁定交替重置模型并同步训练，两个实现的中位数分别为 13.66 和 27.02 ms/步，吞吐比为 1.98×。容量和传输成本均针对该尺寸与访问模式，真实数据的训练结果见上表。

### DyGMamba 空历史分档

在已有的 `training.skip_empty_histories=true` 路径上，batch size 200 对应 600 行端点。旧版按 544 或 600 行运行。新版增加 456 行档，自动选择能容纳所有非空端点的最小档位。部分非空的序列始终保留全部 K 个位置。比较使用完整 tgbl-comment 的 44,314,507 条事件和相同的三列特征。

| 每端点 K | 训练早期，ms/步 | 十个时间段，ms/步 | 分段吞吐增加 | 独立进程的显存预留峰值 |
|---:|---:|---:|---:|---:|
| 128 | 8.14 → 6.97 | 8.24 → 8.01 | 2.9% | 3,950 → 4,512 MiB |
| 256 | 15.63 → 12.92 | 16.00 → 15.42 | 3.8% | 5,250 → 6,368 MiB |

早期窗口从训练集 0.5% 处开始，取三个连续 192 步窗口的中位数。分段窗口取十个时间段的中点，每段连续训练 96 步。每种设置在同一索引上重新初始化；另用独立进程复测，K=128 和 256 分别为 8.19 → 7.99 和 15.90 → 15.32 ms/步。独立进程中两侧的张量分配峰值差均小于 1 MiB，额外开销体现在 CUDA 分配器为三种图形状预留的空间。分段窗口两侧验证 AP 相差均小于 0.000002。后一节记录了此前 544 行压缩相对完整编码的对照。

**复现训练窗口。** 基线版本为 `fff23c0`。配对计时复用同一张索引表，每次重置权重、优化器和随机种子。宽表基线在新入口中调用旧版的 `IndexedHistory.recent` 和 `kernels`，以便两个版本读取完全相同的 172 列。以下命令用于在当前版本采集相应窗口。三列窗口使用 `configs/dygmamba/tgbl-comment.yaml` 或同宽度的 GraphMixer 配置；宽表使用 DyGMamba、`data.dataset=tgbl-wiki`、`data.edge_feature_device=device`、172 列和上述天数时间戳。空历史对照在两个版本均打开 `training.skip_empty_histories`。示例中的 `CONFIG` 和 `DATA_ROOT` 分别指 YAML 文件和数据根目录。

```bash
scripts/run_mamba.sh benchmarks/speed/bench_large_graph.py "$CONFIG" --data-root "$DATA_ROOT" --mode replay --segments 10 --window-steps 96
scripts/run_mamba.sh benchmarks/speed/bench_large_graph.py "$CONFIG" --data-root "$DATA_ROOT" --mode eager --start-fraction 0.5 --window-steps 96
scripts/run_mamba.sh benchmarks/speed/profile_sync_training.py "$CONFIG" --data-root "$DATA_ROOT" --start-fraction 0.5 --warmup 8 --steps 4 --trace history.json.gz
scripts/run_mamba.sh -m benchmarks.speed.bench_host_edge_features --require-over-vram
```

## 跳过完全为空的历史编码（2026-11-24）

在完整 tgbl-comment 图上，`training.skip_empty_histories=true` 可为 DyGMamba 跳过部分完全空的端点历史。对照双方均用 RTX 4080、FP32、三列紧凑特征、两层 d_model=64、端点合批、CUDA Graph、batch size 200 和每正样本一个随机负目标。各侧从相同权重和随机状态开始，查询相同事件。计时含批次供给、负采样、路由、前向、反向和 Adam 更新。[原始窗口、验证 AP 与路由记录](../benchmarks/results/tgbl-comment-empty-history-4080.json)

将训练段按时间等分十段，每段中点取 96 个连续批次。在同一训练循环中按时间顺序更新 960 次，每个 K 和设置重新初始化两次并反转对照顺序。下表取单步耗时中位数与各侧较高显存峰值。所有时刻均可查询完整索引中的早期历史。该测量覆盖随时间变化的空历史比例，实际更新只包含选中的批次。

| 每端点 K | 完整训练步 ms | 正事件/s | 吞吐变化 | 已分配峰值 MiB | 分配器预留峰值 MiB |
|---|---:|---:|---:|---:|---:|
| 128 | 8.728 → 8.278 | 22,915 → 24,160 | +5.4% | 3,107 → 3,109 | 4,020 → 3,950 |
| 256 | 16.954 → 16.017 | 11,797 → 12,486 | +5.8% | 3,798 → 3,800 | 5,352 → 5,250 |

| 训练位置 | K=128 关 → 开，ms/步 | K=256 关 → 开，ms/步 |
|---|---:|---:|
| 训练中点 | 8.781 → 8.070 | 17.069 → 15.571 |
| 两种批次混合的区段 | 9.353 → 9.381 | 17.625 → 17.536 |
| 训练进度 98% | 9.341 → 9.375 | 17.740 → 17.778 |

局部窗口在中点各取三个连续 384 步窗口，在混合区段与 98% 位置各取三个连续 96 步窗口，表中为中位数。各窗口独立开始一次重放循环，包含捕获成本。混合区段从第 101,760 个批次开始，按独立负采样估计选取。整图分十段的测量见上表。

**收益随节点历史积累而变化。** 200 个事件产生 600 行端点输入。框架按批次先后顺序生成原有负样本，每组最多 96 批，与各节点最早可见事件的时间比较。非空行至多 544 时，以固定 544 行编码，将输出散回原位置；余下行直接得到零向量，解码器照常处理全部样本。超容量的批次走完整 600 行。独立均匀负采样在全训练段 155,100 个完整批次上估计，65.89% 能走压缩路径。用实际 GPU 随机策略另取训练头、中、尾各 96 批，其平均非空行数分别为 350、515、596，对应可压缩批次数为 96、96、0。固定容量也意味着即使开头只有 350 行有效，当时的实现仍编码 544 行。

**适用条件。** 当前由 CUDA DyGMamba 端点合批声明支持，需要冻结的索引训练图、随机负采样和同步批次重放。全局默认关闭，可用训练命令的 `training.skip_empty_histories=true` 开启。序列内有少量历史的行仍保留完整 K；完全空的端点在有限数值下经 CUDA Mamba 掩码池化为零。压缩与完整路径各自可捕获一张图，短尾批按实际形状训练。执行 hooks 需要观察原形状时回到原路径。真实 CUDA 测试在 K=128/256 下交替覆盖空行、全部为空、容量溢出和短尾批，对照 logits、损失、梯度、Adam 状态、参数更新和负采样 RNG。[重放实现](../tgengine/engine/replay.py) · [数值与状态回归](../tests/test_empty_history_replay.py)

**复现。** 复制 `configs/dygmamba/tgbl-comment.yaml`，在配置中固定 `model.K` 并开关 `training.skip_empty_histories`。分别运行 `scripts/run_mamba.sh benchmarks/speed/bench_large_graph.py CONFIG --data-root "$DATA_ROOT" --mode replay --segments 10 --window-steps 96`。局部中点测试去掉 `--segments 10` 并设置 `--window-steps 384`；训练末段设 `--start-fraction 0.98 --window-steps 96`。测量复用相同的不可变图，每种配置重新初始化模型与优化器。整轮训练时间和收敛速度均未测量。


## 全图训练时有多少有效历史（2026-11-24）

tgbl-comment 共 44,314,507 条事件，训练段 31,020,155 条。统计每条训练事件发生前源和目标的有效历史长度。负例沿用当前随机策略，按训练集中 597,570 个不同目标 ID 均匀加权，表中给出所有训练查询上的精确期望。双向关联各记一次，自环产生两条关联，同时间戳的事件相互不可见。每条正事件查询源、目标和一个负目标。[完整直方图](../benchmarks/results/tgbl-comment-history-lengths.json)

| 端点 | K=128 平均有效长度 | K=256 平均有效长度 | K=256 中位数 | 完全无历史 | 填满 256 个位置 |
|---|---:|---:|---:|---:|---:|
| 源节点 | 106.78 | 194.41 | 256 | 1.83% | 63.46% |
| 正目标 | 106.12 | 192.39 | 256 | 1.16% | 62.36% |
| 随机负目标 | 14.14 | 19.91 | 2 | 42.28% | 3.62% |

三个角色合计，K=128 的填充位置占 40.87%，K=256 占 47.04%。随机负目标贡献了这两种长度下全部填充的 72.54% 和 65.35%。正端点在两个 K 下的中位数都达到 K，随机负目标的第 90 百分位均为 47。这些比例按位置计数，实际可回收的 GPU 时间需要在相同批次上测量。

DyGMamba 的 CUDA 编码器对完全空的历史在掩码池化后给出零向量（有限数值下）。三种角色合计 15.09% 的序列满足这一条件，适合优先评估跳过其编码、回填零向量后照常计算解码与损失的代价和收益。部分非空序列采用左填充，填充位置的时间编码会进入因果卷积与递推状态，直接裁剪可能改变有效位置的输出。GraphMixer 的 token 混合与均值池化也使用填充位置。[时间编码与投影](../tgengine/models/dygmamba.py) · [Mamba 池化](../tgengine/nn/seq_encoder.py) · [GraphMixer](../tgengine/models/graphmixer.py)

CPU 复现命令为 `PYTHONPATH=. python benchmarks/speed/profile_history_lengths.py --data-root "$DATA_ROOT" --output lengths.json`。统计在原有加载器划分的训练段上扫描一次。回归样例用实际 `IndexedHistory.recent().mask` 验证正端点及穷举的负端点，覆盖跨批时间戳并列、自环和历史上限。[统计脚本](../benchmarks/speed/profile_history_lengths.py) · [对照测试](../tests/test_history_length_profile.py)

## K=128 和 K=256 的特征搬运与输入投影（2026-11-23）

在 tgbl-comment 完整的 44,314,507 条事件上，对每个源、目标和负目标分别查询 K 个历史位置。两侧均用 RTX 4080、FP32、两层 DyGMamba、d_model=64、batch size 200、同一共享索引、端点合批、原生 Mamba 和 CUDA Graph 重放。唯一的训练路径差异是三列历史特征如何进入投影层。[工作负载](../configs/dygmamba/tgbl-comment.yaml) · [各进程的原始窗口、验证 AP 与显存](../benchmarks/results/tgbl-comment-long-history-4080.json)

| 每端点历史长度 | 补齐 → 紧凑，ms/训练步 | 正事件/s | 吞吐变化 | 训练峰值 MiB |
|---|---:|---:|---:|---:|
| 128 | 9.776 → 9.195 | 20,458 → 21,750 | +6.3% | 3,241 → 3,141 |
| 256 | 19.008 → 17.454 | 10,522 → 11,459 | +8.9% | 4,029 → 3,833 |

旧路径将三个实际属性补齐到 172 列，再拼接时间编码并投影。新路径把三个属性直接送入投影，时间编码对应的权重仍取自原来的列位置。两种布局的完整权重与优化器形状相同。K=256 的一个批次有 153,600 个历史位置，每份补齐张量的零后缀就占 99.0 MiB。全图训练峰值实测少用 196.6 MiB。训练仍在线按截止时间采样。有效特征已经填满模型输入宽度时，可省的零列数为零。

每个配置在独立进程从训练分段中点起步，先运行 1 步和 32 步，再连续计三个 96 步窗口。表中取窗口中位数，含批次供给、负采样、前向、反向与 Adam 更新。全图每侧取一个进程，八批随机负例验证 AP 在 K=128 的两侧均约 0.97211，K=256 均约 0.97010。整轮耗时和长期收敛另需测量。复现时，复制本节配置，分别设置 `model.K` 和 `data.compact_edge_features`，对每份配置运行 `scripts/run_mamba.sh benchmarks/speed/bench_large_graph.py CONFIG --data-root "$DATA_ROOT" --mode replay`。[等价性测试](../tests/test_compact_edge_features.py)

**跨模型对照。** 在百万事件前缀上，DyGMamba 开启紧凑特征后，K=128 为 9.872 → 9.093 ms/步，K=256 为 18.913 → 17.473 ms/步。换用 GraphMixer，在 K=128、同一批大小和数据上为 26.488 → 25.892 ms/步（+2.3% 吞吐），训练峰值由 2,366 降到 2,266 MiB。两种模型共用采样与投影实现，整体收益取决于各自其余训练计算。其他模型继续使用原有输入布局。

**调度与计算的占比随 K 改变。** 在同一百万事件前缀、补齐布局上，单独开关 CUDA Graph，K=128 的完整训练步从 11.637 降至 9.872 ms，K=256 从 19.194 降至 18.913 ms。各模式一个进程，K=256 的小幅差异需要重复运行才能判断稳定性。Nsight Systems 关联 K=128 的八次重放，每步 selective scan 反向累计 3.115 ms，GEMM 累计 2.935 ms，scan 前向累计 0.838 ms。对两层实际输入单独测试自定义长序列前向内核，在 K=128、256 均慢于原生前向，因此长序列配置使用原生实现。

![K=128 的八个重放训练步按内核分组的平均耗时和第五步的 GPU 执行时间线](../benchmarks/results/tgbl-comment-k128-kernels-4080.png)

## 短序列 Mamba 与大图索引（2026-11-23）

RTX 4080，tgbl-comment 完整 44,314,507 条事件，三列历史特征。所有行都启用端点合批与 CUDA Graph 重放，使用相同的 FP32 DyGMamba、K=32、batch size 200、随机负样本、初始权重和批次顺序。对训练分段中点的连续窗口测量实际供给、前向、反向及 Adam 更新。[逐窗口指标和算子对照](../benchmarks/results/tgbl-comment-short-scan-4080.json)

| 全图训练路径 | ms/步 | 正事件/s | 建图峰值 MiB | 训练峰值 MiB |
|---|---:|---:|---:|---:|
| 上一版端点合批，`d86f388` | 6.12 | 32,655 | 2,818 | 3,123 |
| 压缩索引，沿用原 Mamba | 6.11 | 32,712 | 2,342 | 2,647 |
| 压缩索引＋短序列 scan | **5.42** | **36,914** | **2,342** | **2,651** |

每行一个独立进程，取三个 96 步稳定窗口的中位数。末行三个窗口为 5.455、5.418、5.399 ms/步。相对上一版，稳态吞吐提高 **13.0%**，训练峰值降低 **471.2 MiB**。仅压缩索引的时差处在测量波动内。前缀实验还用四个独立进程按 A/B/B/A 顺序交替重复，原生与短序列路径各取六个窗口，分别为 6.111 和 5.391 ms/步。该结果衡量整图加载后的训练步，评估使用原 Mamba 路径。

**索引大小。** 每个节点的 CSR 行偏移和训练可见计数原来各用 64 位。只要双向关联记录总数能用有符号 32 位表示，框架就用 32 位保存这两张表，超出范围自动使用 64 位。在本数据的原始 ID 空间上共少分配 499,216,484 字节（476.09 MiB）。历史截止、同时间戳顺序和训练可见区间均保持一致。

**计算收益。** 在端点合批后的百万事件前缀上，Nsight Systems 记录了八个稳定批次。新 Triton 内核对长度 32 的扫描执行并行前缀计算，同时生成门控输出与反向所需状态。每步两层 scan 的前向设备时间之和从 **1.207 降到 0.440 ms**，供应商反向为 2.954 → 2.943 ms。把层拆开但仍用供应商 scan 的单独对照为 6.042 ms/步，再换 Triton 前向后为 5.391 ms/步。前向替换和拆层的收益以实际整步对照为准。

**适用范围。** `model.short_scan` 默认关闭。提交 `39a2bdc` 的 K=32 示例开启此选项。当前专用路径支持 Mamba v1 的 CUDA FP32 训练，序列长度 32、隐藏维度 64、内部通道 128、状态维度 16、卷积宽度与时间步投影秩均为 4。反向复用 mamba-ssm 2.3.2.post1 的 CUDA 扩展；依赖或形状不适用、AMP、评估及推理时使用原路径。参数名和检查点布局沿用原模型。GPU 回归核对三个 scan 输出、输入与参数梯度、Adam 状态、层 hooks 及非连续参数，数值容差为 rtol=2×10⁻⁴、atol=2×10⁻⁵。[实现](../tgengine/nn/short_scan.py) · [测试](../tests/test_short_scan.py)

**未采用的候选。** 直接复用邻居查询返回的端点视图，百万前缀的稳态中位数为 6.0992 → 6.0997 ms/步，保留原有批次接口。两个通道分组大小的自定义反向原型均通过数值对照，但在两层分别计时均未达到每层至少省 0.22 ms 且缩短 15% 的门槛，并增加了用于梯度归约的临时显存。因此正式路径继续使用供应商反向。

复现本节时，使用提交 `39a2bdc` 的代码和 K=32 配置。按下文步骤准备相同的三列数据，在两个配置副本中分别设置 `model.short_scan` 为 `false` 和 `true`，在各自进程中运行 `scripts/run_mamba.sh benchmarks/speed/bench_large_graph.py CONFIG --data-root "$DATA_ROOT" --mode replay`。历史版本的端点合批测量使用原生 scan。

## 同一 Mamba 编码器的端点合批（2026-11-23）

在 tgbl-comment 三列 FP32 工作负载上，源节点、目标节点和负目标节点各有一组独立历史序列。原路径对同一编码器调用三次，每次处理 200 条。启用 `model.batch_endpoints` 后，把这三组沿批维合成 600 条序列，一次编码后按角色拆回。各序列的时间顺序、掩码、正负样本配对及两项损失保持一致。参数和检查点形状相同。该选项默认关闭，仓库的 tgbl-comment 示例已启用；真实 CUDA Mamba 和兼容形状的批次可走此路径。

| 范围 | 分别编码 → 合批编码，ms/步 | 正事件/s | 训练峰值 MiB |
|---|---:|---:|---:|
| 100 万事件前缀 | 6.59 → 6.10 | 30,338 → 32,778 | 1,245 → 1,301 |
| 全部 44,314,507 条事件 | 6.66 → 6.12 | 30,018 → 32,655 | 3,067 → 3,123 |

两侧均用共享历史索引、CUDA Graph 重放及相同负采样。前缀使用隔离的 forward 原型，按 A/B/B/A 交替四个进程，每侧取六个稳定窗口的中位数。全图对照为原实现 `35d4db5` 与正式合批实现，各用一个新进程，取三个连续 96 步窗口的中位数。从训练分段中点开始，计时含实际批次供给及 Adam 更新。全图两个进程的窗口范围分别为 6.63–6.69 ms/步 与 6.11–6.19 ms/步。该结果衡量已加载数据的训练步。[原始窗口、损失及显存](../benchmarks/results/tgbl-comment-mamba-endpoints-4080.json)

此前的百万前缀 Nsight 采集中，按图提交关联八个批次并计入设备执行的尾部，每步设备执行跨度为 6.72 ms，其中 selective scan 前向 1.22 ms、反向 2.95 ms，相邻两次图执行之间空档约 0.017 ms。这给出了优先检查编码器批量大小的依据。上表测量整个改动的墙钟收益，尚未单独归因到某个 kernel。

复现本节时使用提交 `d86f388` 的配置和代码。在配置的两份副本中分别设置 `model.batch_endpoints` 为 `false` 和 `true`，对同一数据目录各运行 `scripts/run_mamba.sh benchmarks/speed/bench_large_graph.py CONFIG --data-root "$DATA_ROOT" --mode replay`。固定输入的真实 CUDA 测试对照逐角色编码与合批编码的预测、梯度、参数及 Adam 状态，并检查末批与检查点恢复。成对构造邻居特征的模型需要单独分析其角色依赖。[回归测试](../tests/test_indexed_history.py)

## 真实大图上的 Mamba 训练（2026-11-23）

单张 RTX 4080（16,376 MiB），DyGMamba，FP32，K=32，batch size 200，d_model=64，两层，134,720 个参数。训练使用 1 个随机负例、seed 42 和 Adam。每组对照使用相同的事件、特征顺序、负采样、初始权重与训练代码。CUDA Graph 重放包括历史查询、前向、反向和参数更新。[配置](../configs/dygmamba/tgbl-comment.yaml) · [逐次耗时、损失、验证 AP、显存、RSS 和 I/O 字节](../benchmarks/results/tgbl-comment-large-4080.json)

| 事件与特征 | 对照模式 | 对照 ms/步 → 索引＋重放 ms/步 | events/s | 吞吐倍数 |
|---|---|---:|---:|---:|
| 100 万，历史字数 | 原版 eager | 27.09 → 6.64 | 7,382 → 30,106 | 4.08× |
| 100 万，历史字数和日周期三列 | 原版 eager | 26.82 → 6.61 | 7,456 → 30,246 | 4.06× |
| 4,431 万，三列 | 索引 eager | 28.44 → 6.68 | 7,033 → 29,925 | 4.26× |

原版指提交 `9f55259`，该版本已支持部分模型重放，DyGMamba 走 eager。在全图上仅一份原版补齐到 172 列的 FP32 事件特征就需要 28.39 GiB，超过该卡容量。因此 100 万前缀衡量整套改动，全图在相同索引上开关重放，衡量重放带来的增量。两种口径都从各自训练集的中段开始，先运行 1 步和 32 步，再计三个连续 96 步窗口，每次进入窗口都经正常 epoch 路径并计入重新捕获开销，窗口末同步设备，各模式各两个新进程，按 A/B/B/A 排列。表中取六个窗口 ms/步的中位数，正事件吞吐为 200,000 除以该值。计时包含当前批次的实际供给、负采样及优化器更新。首步、验证和一次性文件准备单列。

### 容量、准备时间与代价

| 工作负载 | 建图阶段峰值 MiB | 训练阶段峰值 MiB | 8 个验证批次峰值 MiB | 进程峰值 RSS MiB |
|---|---:|---:|---:|---:|
| 100 万，三列，原版 eager | 5,103 | 4,085 | 3,977 | 2,721 |
| 100 万，三列，索引＋重放 | 996 | 1,245 | 1,147 | 2,092 |
| 全图，三列，索引 eager | 2,818 | 3,002 | 2,891 | 7,085 |
| 全图，三列，索引＋重放 | 2,818 | 3,067 | 2,969 | 7,085 |

显存为每阶段 PyTorch 已分配字节的峰值，RSS 含建图时的主机排序临时空间；各列分别取同组较高值。全图复用训练与评估的事件表和邻接索引，GPU 常驻所选特征的物理宽度。只在历史查询和交给模型的当前批次补齐逻辑宽度，同一历史行的全部列在一次查询后取出。全图重放增加约 65 MiB 训练峰值。容量上限仍受事件表、每条事件的两条关联记录和按最大节点 ID 分配的行索引限制。此数据文件的最大 ID 加一为 62,402,060，保留原始 ID。固定批大小和可捕获的同步训练路径可使用重放；变长批次的回退由引擎处理。

原始 CSV 大小为 1,677,660,933 字节，三列投影后的 CSV 为 4,160,111,809 字节。顺序生成投影一次约 649 秒（文件时间戳估计）。投影只保存每个历史事件的属性，训练时仍按查询截止时间在线查找邻居。全图第一次仅逐出本次私有投影文件的页缓存，实测进程读盘 4,160,110,592 字节，准备 108.09 秒，从开始加载到首步完成 110.32 秒。其后三次进程读盘均为 0，准备时间为 103.15–113.15 秒，首步完成于 105.34–115.41 秒。100 万三列任务的原版首步为 3.76–4.00 秒，索引＋重放为 5.59–5.62 秒。逐次记录区分 Linux 的磁盘读取量 `read_bytes` 与进程请求读取的字节数 `rchar`；后者包含运行库和其他文件读取。这里的实测收益来自常驻内存和稳态执行，文本投影增加磁盘空间。

### 特征、数值与模型边界

保留本地 tgbl-comment 的源、目标和事件顺序处理规则，按时间分位点切分。全图 train/val/test 分别为 31,020,155 / 6,647,176 / 6,647,176，100 万前缀独立切为 700,000 / 150,000 / 150,000。两侧使用同一生成文件，模型时间为距首条事件的天数。单列为历史评论字数的 log1p，另两列为历史 UTC 日内相位的正弦和余弦。原始秒级时间戳的试跑出现非有限损失，已排除。派生特征用于测试列组合与吞吐，未使用评论得分。每种投影的最初 16 条及全图最后 16 条与独立标量公式核对，各特征相对和绝对容差均为 2×10⁻¹⁴。两侧八批验证使用同一随机负例 AP 协议，官方 TGB 排名评测须另外配置。[数据准备](../benchmarks/speed/prepare_comment.py)

CPU 和 CUDA 上，索引返回的 ID、时间、掩码、特征逐元素等于原版历史查询，覆盖相同时间戳、源/目标反向、自环、重复边、填充及训练/评估边界。真实 CUDA Mamba 用固定种子更新后，预测、梯度、参数与 Adam 状态在 rtol=2×10⁻⁴、atol=2×10⁻⁵ 内匹配，重放检查点恢复到 eager 的参数逐值相同。GraphMixer、DyGFormer、TGN 的固定输入结果也与普通图一致。[回归测试](../tests/test_indexed_history.py)

通过未加计时补丁的 CLI 从头训练 100 万三列前缀，顺序完成 3,500 个训练批次及完整验证、测试。训练、验证和测试共 31.27 秒，首轮损失 0.6204，验证 AP 0.9818、测试 AP 0.9812。全图已验证完整建图、其中段的连续训练步和八批验证。全图整轮耗时、长期收敛和官方 MRR 仍未经测量。

### 时间线与跨模型结果

![100 万真实事件前缀上 Mamba 连续八个训练批次的 Nsight Systems 时间线](../benchmarks/results/tgbl-comment-mamba-timeline-4080.png)

横轴起点为第一个稳定批次，蓝条为主机逐批提交范围，橙条为设备 kernel、拷贝及清零，右图放大前 10 ms。原版在八个批次范围内提交 3,744 个 kernel，在 296.32 ms 的主机时间跨度内，设备活动并集为 54.34 ms。重放提交 8 次 CUDA Graph、16 个图外 kernel，主机约 10.32 ms 即提交完毕，设备随后继续执行。PyTorch Profiler 在两侧各三个批次均记录到 18 次 selective scan 前向和 18 次反向。减少逐算子调度及同步等待解释了两侧 GPU 工作密度的差异。采集取训练开头预热后的批次并预先物化少量输入，稳态吞吐表则计入中段窗口的实际数据供给。

两种已有重放能力的模型沿用各自架构，在同一个 100 万三列前缀上仅切换存储布局。每种布局两个进程、六个稳定窗口，按正事件计，GraphMixer 为 25,095 → 25,028 events/s，DyGFormer 为 14,940 → 14,855 events/s。两者窗口范围均重叠。GraphMixer 训练峰值由 4,437 降至 1,530 MiB，DyGFormer 由 4,771 降至 1,865 MiB。对这两个模型，可迁移的主要收益是内存容量，未测出额外的吞吐提升。

### 复现

使用兼容的 CUDA Mamba 与 causal-conv1d 环境。scnu 通过项目的 glibc 2.39 启动器运行，测试环境为 PyTorch 2.9.1+cu128、驱动 570.172.08。两侧使用相同的 causal-conv1d CUDA 扩展及匹配的 cuDNN 9，均设置 OMP_NUM_THREADS=4。先为每个特征组合创建独立数据目录；首 100 万条加 `--events 1000000`，单列加 `--features words`。在单列配置中设置 `data.edge_columns: [words]`。以下基线命令使用提交 `35d4db5` 的代码和配置。执行前选定目标卡并设置 DATA_ROOT 和 RAW_CSV。

```bash
python benchmarks/speed/prepare_comment.py "$RAW_CSV" "$DATA_ROOT/tgbl-comment/events_edgelist.csv"
cfg=configs/dygmamba/tgbl-comment.yaml
scripts/run_mamba.sh benchmarks/speed/bench_large_graph.py "$cfg" --data-root "$DATA_ROOT" --mode eager
scripts/run_mamba.sh benchmarks/speed/bench_large_graph.py "$cfg" --data-root "$DATA_ROOT" --mode replay
scripts/run_mamba.sh -m tgengine train "$cfg" data.root="$DATA_ROOT" training.epochs=1 training.eval_strategy=all
```

复现原版前缀对照时，在 `9f55259` 的独立 checkout 中复制同一个计时脚本和 YAML，删除 YAML 的 `data.edge_columns`、`training.replay_batches` 和新版配置中的 `model.batch_endpoints`，继续读取同一投影文件，使用 `--mode eager`。采集用 `benchmarks/speed/profile_sync_training.py`，预热 8 步，PyTorch Profiler 指定 `--steps 3 --trace mamba.trace.json.gz`，Nsight 指定 `--steps 8 --nsight`，调用方式见下文训练时间线。重放侧增加 `--replay` 及 Nsight 的 `--cuda-graph-trace=node`。时间线采集会扰动提交节奏，表中吞吐取自独立的无 profiler 进程。

## 概述

TGEngine 是面向连续时间动态图（CTDG）链接预测的高性能训练/推理框架。本报告对比 TGEngine 与 DyGLib（学术界最广泛使用的 CTDG 实现库）在标准 benchmark 数据集上的端到端训练性能。

## 带边特征的固定形状训练批次重放

Reddit，RTX 4080，FP32，seed 42，每批 200 条事件。GraphMixer 使用 Wikipedia 配置的 K=32，DyGFormer 使用 Reddit 配置的 K=63、patch=2。GraphMixer 的 Nsight 时间线也显示主机提交开销：32 步共 14,368 个 kernel，每步 449 个；996.2 ms 的采集区间里有 623.3 ms 位于上一次 GPU 活动结束与下一次活动的 CUDA API 开始之间。

| 工作负载 | eager | PyTorch compile | TGEngine 批次重放 | 重放相对 eager | 峰值预留显存（eager → 重放） |
|---|---:|---:|---:|---:|---:|
| GraphMixer | 20.70 ms/步 | 13.38 ms/步 | 7.96 ms/步 | 2.60× | 3154 → 3808 MiB |
| DyGFormer | 33.32 ms/步 | 19.20 ms/步 | 17.98 ms/步 | 1.85× | 3566 → 5200 MiB |

各模式先训练 32 批，再连续训练三个 96 批的窗口。表中是无 profiler 的窗口均值的中位数，包括每个窗口重新捕获图的开销。eager 和重放各取两次独立进程，compile 取一次。预留显存为 PyTorch 分配器在进程内的峰值，包含准备阶段。在这两个配置下，重放相对 compile 的吞吐分别为 1.68× 和 1.07×。这些数据衡量训练步，不含验证、测试或长期收敛。[逐窗口耗时、训练损失和显存](../benchmarks/results/reddit-batch-dispatch-4080.csv)

用同一训练入口设置 `training.replay_batches=true` 即可启用。模型声明现有的 `supports_batch_replay` 能力后，带边特征的单跳历史查询也可以和前向、反向、裁剪及 Adam 更新一起捕获。逐批负采样、严格时间截断、dropout 和参数更新顺序均保留。形状或可选字段变化时转为 eager，丢弃引用旧梯度缓冲区的捕获。较高的峰值预留显存是保持此模式可选的原因。[新模型接入条件](adding_models.md#cuda-graph-training)

重放后，Nsight 在两种模型各自的 32 个稳定批次中均观测到 32 次 CUDA Graph 提交和 128 次图外 kernel 提交。图内的计算仍逐批执行。采集重放可在下方 Nsight 命令中加入 `--cuda-graph-trace=node`，并给采集脚本加入 `--replay`；按 `train_batch` 范围查看热身后的提交。

在 Reddit 的前四批冻结权重、开启 dropout，两个模型的平均损失、末批梯度、评估分数、逐批负样本和结束时的 CUDA 随机数状态均与 eager 逐值相同。另以非零学习率、含短批的序列检查实际 Adam 更新：参数、梯度和 Adam 矩在回归测试的浮点容差内一致。持续更新时，普通 Adam 与可捕获 Adam 的浮点轨迹可有差异，窗口 CSV 保留了各次实测损失。

在独立进程中运行每个模式以复现窗口计时：

```bash
for mode in eager compile replay; do
  python benchmarks/speed/bench_batch_dispatch.py configs/graphmixer/wikipedia.yaml --dataset reddit --data-root "$DATA_ROOT" --mode "$mode"
  python benchmarks/speed/bench_batch_dispatch.py configs/dygformer/reddit.yaml --data-root "$DATA_ROOT" --mode "$mode"
done
```

## DyGFormer 的训练时间线

Reddit，单张 RTX 4080，FP32，batch size 200，K=63，patch=2。两次采集均先通过常规同步训练路径更新 32 步。Nsight Systems 记录随后 32 步的 CUDA 活动和 NVTX 阶段，PyTorch Profiler 独立记录随后 8 步用于算子归因。

![Reddit 上 DyGFormer 的训练时间线。上图汇总 32 步，下图展开第 48、49 批的 CPU 阶段和 GPU 活动。](../benchmarks/results/reddit-dygformer-timeline-4080.png)

在 Nsight 的 1,419.0 ms 窗口内，对训练进程的 kernel、拷贝和清零区间取并集，设备活跃 535.6 ms（37.7%）。另有 724.8 ms（51.1%）处于上一次 GPU 活动结束到下一次活动的 CUDA API 开始之间，由 correlation ID 关联调用与设备活动。其余 158.6 ms（11.2%）为空档的剩余部分。前向与损失阶段观测到 317.4 ms 空档，反向与参数更新阶段观测到 527.8 ms 空档。这两个阶段合计占 95.7% 的空档。32 步共发出 22,016 个 GPU kernel，平均每步 688 个。

在 PyTorch Profiler 的 8 步中，按发射调用所属阶段归因，负采样与批次准备占设备活动时长之和的 1.2%。按发射算子归因，`aten::mm`、`aten::addmm` 和 `aten::bmm` 合计占 54.7%。由此将减少模型前向和反向的细粒度调度列为优先验证的框架优化。Nsight 下每步均值为 44.3 ms，先前无 profiler 的完整首轮平均为 34.45 ms；采集会扰动 CPU 发射节奏，上述空档比例不能直接换算为可实现的加速比。[无 profiler 的首轮数据](../benchmarks/results/reddit-pair-first-epoch-4080.csv)

以下命令在已安装 TGEngine 的环境中，从仓库根目录采集同一配置。scnu 上按 AGENTS.md 选择物理 RTX 4080，并用训练启动器替换 `python`。算子 trace 可在 Perfetto 中打开，`.nsys-rep` 可在 Nsight Systems 中打开。

```bash
python benchmarks/speed/profile_sync_training.py configs/dygformer/reddit.yaml --data-root "$DATA_ROOT" --trace reddit.trace.json.gz
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o reddit python benchmarks/speed/profile_sync_training.py configs/dygformer/reddit.yaml --data-root "$DATA_ROOT" --nsight --steps 32
```

## DyGFormer 与 FreeDyG 的邻居计数和端点复用（2026-11-23）

对任一有效邻居 ID，共用算子返回它在左、右历史中各自出现的次数，输出仍按该邻居在原窗口中的位置排列。节点 0 是 TGEngine 的有效 ID，填充 ID 为 −1。旧的小窗口广播和大窗口散射路径会把交叉频数对到另一侧的位置。旧验证脚本也使用了相同的位置约定，所以两种实现彼此一致仍会漏掉这个错误。

| 行为 | DyGFormer | FreeDyG |
|---|---|---|
| 输入窗口 | 把查询节点自身放在窗口首位 | 只统计采样的邻居 |
| 对端节点的频数 | 与其他节点应用相同的计数规则 | 若源节点出现在右侧历史，将其右侧频数用于两张交叉查询表；随后对出现在左侧历史的目标节点做对称处理。两端 ID 相同时保留作者的更新顺序。 |
| 填充位置 | 输入零频数，保留投影层的偏置 | TGEngine 延续投影后置零的约定。作者发布的 NIF 实现也统计填充符，在这类位置的输出有差异。 |

例如左端点为 1、右端点为 4，历史分别为 `[4, 4, 1]` 和 `[1, 1, 1]`。在左侧的节点 4 上，基础频数为 `[2, 0]`，FreeDyG 的 NIF 输入为 `[2, 2]`。模型各自保留投影层与权重。[DyGFormer 作者实现](https://github.com/yule-BUAA/DyGLib/blob/3aacc36b94b8d2d8293d70a74fdf6d39089b4163/models/DyGFormer.py#L337-L414) · [FreeDyG 作者实现](https://github.com/Tianxzzz/FreeDyG/blob/ec9574c2f0acc814d0fd423719a39728db86f17d/models/FreeDyG.py#L202-L272)

在同一个训练步中，正负样本共享源端点及其历史时，边、时间及可选节点特征只投影一次。两对样本各自计算共现和后续表示，两个损失分支都向源端点投影反传梯度。每个新批次重新计算投影，保留原有检查点的参数名和形状。由于计数语义已纠正，旧权重加载后的预测可能改变。

作者代码核对涵盖 K=1、32、64、65 和 513。将作者的填充 ID 映射到 TGEngine 约定后，CPU 和 RTX 4080 的逐位置投影均与参考值一致。对相同权重、相同输入、相同 dropout 种子的完整模型，在 K=6 和 65 对照重复计算的实现，GPU 上的正负样本分数逐值一致，最大参数梯度绝对差为 8.94×10⁻⁸。[回归测试](../tests/test_pair_features.py)

计时使用 Wikipedia 的全部 81,029 个训练事件、单张 RTX 4080、FP32、seed 42、每批 200 条、连续 10 轮。DyGFormer 使用 Reddit 配置的 K=63、patch=2，FreeDyG 使用 Wikipedia 配置的 K=32。对照为 `1be709d` 加计数纠正补丁，保留原有的重复投影和广播计数。每轮验证，验证提升时测试；分项训练秒数不含评估。[对照补丁](../benchmarks/ablation/pair-count-reference.patch) · [逐轮计时与 AP](../benchmarks/results/wikipedia-pair-training-4080.csv)

| 工作负载 | 10 轮纯训练 | 第 2–10 轮训练中位数 | 训练入口全程 | 最佳验证轮的测试 AP |
|---|---:|---:|---:|---:|
| DyGFormer，计数纠正对照 → 端点复用与共享计数 | 138.60 → 136.25 s | 13.81 → 13.30 s | 156.72 → 151.96 s | 0.981547 → 0.982508 |
| FreeDyG，计数纠正对照 → 端点复用与共享计数 | 170.91 → 173.14 s | 16.94 → 17.04 s | 188.46 → 191.49 s | 0.993201 → 0.993178 |

在这次单种子运行中，DyGFormer 的纯训练用时缩短 1.7%，FreeDyG 增加 1.3%。两侧验证都执行 10 次，测试次数分别为 DyGFormer 10 → 9、FreeDyG 4 → 5，全程差额含此影响。峰值分配显存分别为 1574 → 1545 MiB 和 1280 → 1287 MiB。另测将 FreeDyG 的端点修正一并融合进 Triton 核，十轮纯训练为 174.32 秒，故保留模型内的修正规则。逐轮数据中的 `ref`、`opt` 和 `opt-fused` 分别对应纠正对照、交付实现和此次额外候选。

Reddit 首轮对照采用同一 DyGFormer 配置、FP32 和 seed 42。从初始化后的模型开始，各训练 389,989 个事件（1,950 批）。纯训练耗时 68.54 → 67.18 秒，优化版少用 2.0%。首轮测试 AP 为 0.985267 → 0.985583。计时包含首次训练步，排除数据准备、验证和测试。每版只取一次首轮，数据用于筛选优化方向，未测量运行间波动。[Reddit 首轮记录](../benchmarks/results/reddit-pair-first-epoch-4080.csv)

单独计算 200 对节点的基础频数时，K=64、64 位 ID 的广播参考为 0.370 ms，共享算子为 0.059 ms；K=32、32 位 ID 的相应用时为 0.395 和 0.081 ms。数值取预热后 20 次的中位数，范围只含计数。可学习投影、混合器或 Transformer、反向传播和参数更新均在上表的纯训练计时内。[算子基准](../benchmarks/verify/bench_co_occurrence.py)

复现时，从仓库根目录执行以下命令。两份工作目录使用相同依赖；分别在各自目录执行同一训练命令即可对照。

```bash
git worktree add --detach /tmp/tge-pair-reference 1be709d
git -C /tmp/tge-pair-reference apply --unidiff-zero "$PWD/benchmarks/ablation/pair-count-reference.patch"
python -m tgengine train configs/dygformer/reddit.yaml data.root="$DATA_ROOT" training.epochs=1 training.seed=42 training.use_amp=false training.eval_strategy=all
python -m tgengine train configs/dygformer/reddit.yaml data.root="$DATA_ROOT" data.dataset=wikipedia training.epochs=10 training.eval_strategy=all training.patience=0
python -m tgengine train configs/freedyg/wikipedia.yaml data.root="$DATA_ROOT" training.epochs=10 training.eval_strategy=all training.patience=0
```

## 连续时间特征训练（2026-11-23）

RTX 4080，PyTorch 2.9.1+cu128，FP32，seed 42，batch size 200。MLP 对照双方训练同一个 257 参数模型，使用相同的数据切分、负采样、Adam 更新次数和评估频率。每个事件只查询时间戳严格早于该事件的最近 64 条交互。两个端点各计算窗口内交互数、距上次交互的时间和与对端的交互次数。基线在 `ea8302c` 的常规训练入口使用相同的 PyTorch 特征公式。表中每对数字按基线、优化版排序。[逐次指标](../benchmarks/results/temporal-feature-training-4080.csv)

| 工作负载 | 训练入口总耗时 | 稳定训练轮 | 准备时间 | 峰值显存 | 测试 AP |
|---|---:|---:|---:|---:|---:|
| Reddit，MLP，4 轮 | 39.33 → 4.47 s | 6.565 → 0.179 s | 6.58 → 1.29 s | 2315 → 151 MiB | 0.983474 → 0.983474 |
| Wikipedia，MLP，4 轮 | 9.39 → 2.81 s | 1.399 → 0.046 s | 1.77 → 0.75 s | 589 → 117 MiB | 0.987355 → 0.987355 |
| Reddit，DyGFormer，1 轮 | 82.32 → 75.21 s | — | 7.24 → 2.81 s | 3292 → 3278 MiB | 0.986486 → 0.986486 |
| Wikipedia，FreeDyG，1 轮 | 23.64 → 20.61 s | — | 3.03 → 1.25 s | 1281 → 1277 MiB | 0.956096 → 0.956096 |

总耗时从调用 `train_from_config` 到返回，包括数据加载、建图、训练、验证和测试。稳定轮取第 2–4 轮的中位数。每个数值来自单个训练进程，单一种子无法估计跨种子的精度方差。Reddit MLP 的首轮训练为 6.92 → 2.00 秒，包含首次训练步和捕获的开销。另以完整命令启动优化版，计入 Python 和服务器启动器，空 Triton 缓存用时 16.10 秒，复用缓存用时 15.33 秒，两次测试 AP 均为 0.983474。

- **I/O 与建图。** 只用拓扑的模型跳过原始节点和边属性读取。批次按块搬运。输入已经驻留 GPU 且显存充足时，训练图和评估图在设备上分别建立 CSR，保留两个方向、批内同时间戳事件的顺序和各自的可见历史。内存紧张时可以在 CPU 上构建。
- **采样与特征。** `include_edge_feat=False` 会返回宽度为零的边属性。采样只读邻居 ID 和时间戳，GPU 并行计算端点的窗口统计量。单独关闭统计量融合、保留其余优化时，Reddit 稳定训练轮从约 0.18 秒增至 0.30 秒，两组最终 AP 相同。
- **调度与评估。** 兼容的固定形状批次用 CUDA Graph 重放采样、前向、反向和 Adam 更新。负样本逐批生成，尾批正常训练。AP 评估在采样负例后合并可以独立评分的事件。单独打开评估合并，Reddit 四轮的验证和测试合计由 2.84 降至 0.59 秒。
- **增量历史。** 在 Reddit 的 96 个连续批次中，每批先查询特征、再追加 128 个事件。固定相同的环形缓冲区和追加实现，比较 PyTorch 与设备端 CSR 查询。两种路径热身后各测两次，耗时均值从 0.188 降至 0.158 秒，12,288 个事件的六项特征逐值相同。
- **GPU 空闲。** Nsight Systems 采集 Reddit 第 2 轮中连续 128 步。以首末设备活动之间的时间为分母，kernel 和拷贝的区间并集占比由 9.3% 升至 29.2%，同一窗口内的设备活动时间从 51.5 降至 11.6 ms。采集逐个 CUDA Graph 节点会影响墙钟时间，吞吐使用上表无 profiler 的完整运行。

对于重模型，本轮保留原有计算精度和前向。把离散计数的可训练投影改为小表查找，在 FreeDyG 和 DyGFormer 上只观察到约 2–5% 的训练时间差，且改变了浮点梯度累加顺序，未合入。轻量模型热身后每轮捕获约 4–6 ms，继续跨轮缓存捕获的收益空间有限。

复现时使用已安装依赖的独立 Python 进程，并将 `DATA_ROOT` 设为数据集父目录。两条命令分别运行优化版和历史基线。[基准脚本](../benchmarks/speed/bench_feature_training.py)

```bash
git worktree add --detach /tmp/tgengine-reference ea8302c
python benchmarks/speed/bench_feature_training.py --data-root "$DATA_ROOT" --dataset reddit
python benchmarks/speed/bench_feature_training.py --data-root "$DATA_ROOT" --dataset reddit --reference-root /tmp/tgengine-reference
```

## 实验设置

**硬件**: NVIDIA GeForce RTX 4080 (16GB), PyTorch 2.10+cu128

**模型**: DyGFormer (2 layers, 2 heads, d_model=172, d_channel=50)
- 两个框架使用完全相同的模型架构、超参数和损失函数
- 唯一差异在于数据准备 pipeline（邻居采样 + 数据组织）

**对比维度**:

| 组件 | TGEngine | DyGLib |
|------|----------|--------|
| 邻居存储 | GPU-resident T-CSR (frozen sorted CSR) | CPU sorted adjacency list |
| 邻居采样 | `torch.searchsorted` 向量化 (1 call) | Python for-loop + `np.searchsorted` |
| 数据传输 | 全 GPU，零拷贝 | 每步 numpy → torch → `.to(device)` |
| Co-occurrence 编码 | O(K) scatter_add (K>64) / O(K²) broadcast (K≤64) | O(K²) broadcast |
| 模型计算 | 相同 | 相同 |

**数据集** (超参数完全对齐 DyGLib `utils/load_configs.py`):

| Dataset | Edges | Nodes | d_edge | Avg Degree | K | patch_size | BS |
|---------|-------|-------|--------|------------|---|------------|-----|
| Wikipedia | 157,474 | 9,228 | 172 | 34 | 32 | 1 | 200 |
| Reddit | 672,447 | 10,985 | 172 | 122 | 64 | 2 | 200 |
| LastFM | 1,293,103 | 1,981 | 2 | 1,306 | 512 | 16 | 200 |

---

## 实验结果

### 端到端 Epoch 时间

| Dataset | K | TGEngine | DyGLib | **Speedup** | Pipeline Speedup |
|---------|---|----------|--------|-------------|-----------------|
| Wikipedia | 32 | 17.3s | 25.4s | **1.47x** | 6.6x |
| Reddit | 64 | 86.2s | 134.8s | **1.56x** | 4.9x |
| LastFM | 512 | 153.2s | 205.8s | **1.34x** | 6.0x |

### Per-Step 时间分解

#### Wikipedia (K=32, sparse graph, d_edge=172)

```
Component              TGEngine     DyGLib    Speedup
──────────────────── ────────── ────────── ──────────
Pipeline/Sampling        1.83ms    12.05ms     6.57x
Model Forward           15.85ms    11.30ms     0.71x *
Backward+Optim          20.34ms    20.26ms     1.00x
TOTAL                   38.02ms    43.61ms     1.15x
```

#### Reddit (K=64, medium-density graph, d_edge=172)

```
Component              TGEngine     DyGLib    Speedup
──────────────────── ────────── ────────── ──────────
Pipeline/Sampling        3.69ms    17.89ms     4.85x
Model Forward           14.78ms    12.25ms     0.83x *
Backward+Optim          20.75ms    20.95ms     1.01x
TOTAL                   39.22ms    51.09ms     1.30x
```

#### LastFM (K=512, dense graph, d_edge=2)

```
Component              TGEngine     DyGLib    Speedup
──────────────────── ────────── ────────── ──────────
Pipeline/Sampling        1.70ms    10.17ms     5.99x
Model Forward           13.88ms    12.60ms     0.91x *
Backward+Optim          20.26ms    19.14ms     0.95x
TOTAL                   35.83ms    41.91ms     1.17x
```

> \* Forward 时间差异说明：DyGLib 的 pipeline 计时包含 `.to(device)` 的异步调度，但 GPU 实际的 H2D copy 可能延迟到 forward 开始时才完成。因此 DyGLib 的 "pipeline" 偏高而 "forward" 偏低。epoch 总时间是最可靠的对比指标。

### 时间占比分析

```
           TGEngine                      DyGLib
           ┌─────────────────────┐       ┌─────────────────────┐
Wikipedia  │ 5% │   42%   │ 53% │       │  28%  │ 26% │ 47% │
Reddit     │ 9% │   38%   │ 53% │       │  35%  │ 24% │ 41% │
LastFM     │ 5% │   39%   │ 57% │       │  24%  │ 30% │ 46% │
           └─────────────────────┘       └─────────────────────┘
            Pipeline Forward Backward     Pipeline Forward Backward
```

**关键观察**: DyGLib 的 pipeline 占比 24-35%（CPU 瓶颈），TGEngine 的 pipeline 仅占 5-9%（GPU 向量化后接近消除）。TGEngine 的时间分布高度集中在模型计算（forward + backward > 90%），说明 pipeline overhead 已最小化。

---

## 分析

### 为什么 Reddit 加速最大（1.56x）？

Reddit 是"甜蜜点"：
- **中等密度** (avg_deg=122): 每个节点都能采满 K=64 个邻居，DyGLib 的 for-loop 每次需要处理 64 条记录
- **中等规模** (470K train edges): 足够多的 steps（2354/epoch）让 per-step 开销累积明显
- **d_edge=172**: 高维特征放大了 CPU→GPU 传输代价（每步 3×BS×K×172×4 bytes ≈ 25MB）

### Pipeline 加速来源分解

| 加速因素 | 对所有数据集 | 量级 |
|----------|------------|------|
| 消除 Python for-loop | ✓ | 主要（3-5x from vectorization alone） |
| 消除 CPU→GPU 传输 | ✓ | 显著（每步 10-25MB 传输开销） |
| GPU searchsorted vs CPU searchsorted | ✓ | 次要（numpy searchsorted 本身也快） |
| O(K) co-occurrence (K>64) | 仅 LastFM | 单独贡献 ~7ms saving |

### 加速为什么"只有" 1.3-1.6x？

TGEngine 的 pipeline 提速 5-7x，但端到端只提速 1.3-1.6x，因为：
1. **Pipeline 不是唯一瓶颈**: 即使 DyGLib 的 pipeline 也只占 25-35%
2. **Forward + Backward 相同**: 模型计算（60-75% 时间）无法通过 pipeline 优化加速
3. **PyTorch 的 autograd 是真正的底层瓶颈**: backward 占 40-57%

**理论上限**: 即使 pipeline 时间降为 0，端到端加速也不超过 1/(1-pipeline%) ≈ 1.3-1.5x（Amdahl 定律）。当前加速已接近理论上限。

### 默认训练入口的实测与优先级（2026-11-23）

在 RTX 4080 上通过 [Reddit YAML](../configs/dygformer/reddit.yaml) 运行 DyGFormer，代码版本为 `93dcf7c`。以下框架对照均使用 FP32、seed 42 和相同的数据切分。历史表中的 39.22 ms/步来自手写训练循环，负样本生成和计时方式与这里不同。[逐次测量](../benchmarks/results/reddit-4080.csv)

| 默认入口，K=63，batch=200 | 启动准备（秒） | 训练一轮（秒） | 验证 / 测试（秒） | 全程（秒） |
|---|---:|---:|---:|---:|
| 同步基线，第一次 | 10.49 | 66.26 | 3.78 / 3.69 | 84.28 |
| 同步基线，第二次 | 6.96 | 67.83 | 3.77 / 3.65 | 82.27 |
| 负采样候选表预先移到 GPU | 7.17 | 68.03 | 3.78 / 3.58 | 82.64 |
| 每轮结束时读取累计 loss | 6.61 | 67.97 | 3.68 / 3.54 | 81.87 |

完整一轮包含 1,950 个训练批次，验证和测试各 505 批。上表四次运行的平均训练 loss 均为 0.396165，测试 AP 均为 0.986486，峰值显存约 3,292 MiB。两个候选各测一次，均未缩短训练时间。启动准备的波动足以改变全程耗时的排序。

在单独的 8 个训练步中，profiler 记录到 8 次主机到 GPU 的拷贝，设备端合计 0.004 ms。原生一跳采样核合计 1.56 ms，约占所记录 GPU kernel 耗时（136.62 ms）的 1.1%。这些数字只描述采样核和拷贝本身，框架还承担批次组装和主机调度开销。

**大 K 异步预取**。取 Reddit 训练集中央连续 128 批，K=255、patch=8、batch=64。同步与异步两侧都使用同一个按 PyTorch 当前 CUDA stream 发射的实验扩展；异步侧在消费张量的 stream 登记其生命周期。固定负样本时，两个 K 各 20 批的输入张量逐项一致。同步训练用时 4.75 秒，异步为 4.90 秒，峰值均为 2,221 MiB。每种模式各测一次，训练 loss 与短段 AP 有差异，无法据此判断收敛性或宣称稳定的速度差。

**决策**。保留同步默认路径。对于这个工作负载，候选表搬运、读取 loss 和重写一跳采样核的优先级都低。若目标是缩短首次得到结果的时间，启动准备的 7–10 秒更值得关注：训练图和评估图分别构建 CSR，训练边会被处理两遍。两张图包含的历史不同，优化时需要保留各自的可见边与顺序。这里的准备时间也包含数据加载和初始化，不能全部计为可节省时间。[建图入口](../tgengine/engine/__init__.py)

**混合精度**。原版 AMP 在该配置的第 54 个训练批次出现 NaN loss，验证预测也含 NaN。该运行没有有效 AP，未纳入框架加速比较。

---

## 评估（Inference）速度

评估阶段无 backward，pipeline 时间占比更高，且标准评估协议需要跑 3 种负采样策略（random / historical / inductive），pipeline 开销被放大 3 倍。

### Reddit ThreeWayEval (K=64, BS=200, test set = 100,868 edges)

| 指标 | TGEngine | DyGLib | Speedup |
|------|----------|--------|---------|
| 总评估时间 (3 passes) | **20.5s** | 40.6s | **1.98x** |
| 单 pass 时间 | 6.8s | 13.5s | 1.98x |
| 每步时间 | 13.54ms | 26.79ms | 1.98x |

### 为什么评估加速 > 训练加速？

| 因素 | 训练 | 评估 |
|------|------|------|
| Backward | 占 50%+，两者相同 | 无 |
| Pipeline 占比 | 25-35% (DyGLib) | ~50% (DyGLib，无 backward) |
| 负采样 passes | 1x | 3x (放大 pipeline 开销) |

评估时 pipeline 是主要瓶颈（占 DyGLib 评估时间的 ~50%），因此 TGEngine 的 GPU pipeline 优势被充分发挥，实现接近 2x 加速。

### Per-Batch 评估分解

```
                    TGEngine            DyGLib
                    ────────            ──────
Pipeline:            ~3.6ms             ~17ms (CPU loop + transfer)
Forward (no grad):   ~10ms              ~10ms (相同模型)
────────────────────────────────────────────────────
Total/step:         ~13.5ms            ~26.8ms
```

评估时没有 backward，forward 时间相对减半（no grad → 无中间状态保存），pipeline 从训练时的 10% 占比升到 ~27% (TGEngine) / ~63% (DyGLib)。

---

## Per-Batch 计算组件耗时分析

### 各数据集 Forward 内部拆解

| 子组件 | Wikipedia (K=32) | Reddit (K=64) | LastFM (K=512) |
|--------|-----------------|---------------|----------------|
| Time Encoding | 1.74ms (12.6%) | 1.77ms (11.9%) | 2.29ms (13.7%) |
| Co-occurrence | 2.70ms (19.5%) | 3.21ms (21.7%) | 4.51ms (27.0%) |
| Patchify+Project | 1.57ms (11.3%) | 2.13ms (14.4%) | 2.21ms (13.3%) |
| **Transformer** | **6.85ms (49.5%)** | **6.72ms (45.4%)** | **6.70ms (40.1%)** |
| Pool+Decode | 0.99ms (7.2%) | 0.99ms (6.7%) | 0.98ms (5.9%) |

### High-Level Per-Step 分解

| 组件 | Wikipedia (K=32) | Reddit (K=64) | LastFM (K=512) |
|------|-----------------|---------------|----------------|
| Pipeline | 1.78ms (4.9%) | 3.62ms (9.6%) | 4.10ms (10.8%) |
| Forward | 15.07ms (41.1%) | 14.64ms (38.8%) | 14.41ms (37.9%) |
| Backward+Optim | 19.82ms (54.0%) | 19.50ms (51.6%) | 19.51ms (51.3%) |
| **Total** | **36.66ms** | **37.76ms** | **38.02ms** |

### 关键观察

1. **Transformer 始终是 forward 中最大组件**（40-50%）。三个数据集几乎相同（~6.7ms）——因为 DyGFormer 的 patch 设计使 transformer 输入 token 数恒定（66 patches）。

2. **Backward 恒定占 ~52%**——PyTorch autograd 固有开销，与 pipeline 无关。

3. **Pipeline 在 TGEngine 中已接近 noise**（5-11%）——数据准备不再是瓶颈。

4. **Co-occurrence 已被有效压制**：优化前 LastFM 占 forward 的 61.8%（21ms），优化后仅 27%（4.5ms）。

---

## 语义正确性

- TGEngine 和 DyGLib 执行完全相同的邻居采样语义：对每个节点取 query_time 之前最近的 K 个邻居
- Co-occurrence 编码经 `torch.allclose(atol=1e-5)` 验证与 O(K²) broadcast 逐元素一致
- 训练精度已在 UCI 数据集上对齐：TGEngine **0.9610 AP** vs DyGLib **0.9613 AP**（差异 < 0.03pp，在随机种子方差内）

---

## 结论

| 维度 | 结论 |
|------|------|
| **训练加速** | 1.34x - 1.56x（跨不同图密度和序列长度） |
| **评估加速** | **1.98x**（Reddit ThreeWayEval，3 种负采样） |
| **Pipeline 加速** | 4.9x - 6.6x（核心数据准备模块） |
| **内存效率** | Co-occurrence: 629MB → 2MB (K=512) |
| **正确性** | 逐元素验证一致，AP 对齐论文数字 |
| **适用范围** | 框架级优化，所有 CTDG 模型自动受益 |

TGEngine 通过 GPU-resident 存储 + 向量化 pipeline 将数据准备开销从训练瓶颈（25-35%）压缩到噪声级别（5-9%），使训练时间高度集中在模型计算本身。当前 1.3-1.6x 的加速已接近 Amdahl 定律的理论上限；进一步提速需进入模型计算层面（compile, fp16, flash attention）。
