<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo.svg">
    <img alt="TGEngine" src="assets/logo.svg" width="420">
  </picture>
</p>

# TGEngine

TGEngine 是 LinkStream Lab 开发的连续时间动态图训练框架，基于 PyTorch。对于每个带时间戳的交互事件，引擎采样此前发生的邻居交互、读取特征，再将批次交给模型。DyGFormer、FreeDyG、GraphMixer、TGN 和 DyGMamba 共用同一个训练入口。

[English](README.md) · [用户文档](docs/index.md) · [首次 GPU 训练](docs/getting_started.md) · [性能报告](docs/performance_report.md)

## 运行第一个实验

在 Python 3.10 或更高版本的虚拟环境中，安装与 GPU 匹配的 PyTorch 2.4 或更高版本。仓库目前为私有，克隆前请确保 Git 已使用有访问权限的账号认证。[PyTorch 安装指南](https://pytorch.org/get-started/locally/)

```bash
git clone https://github.com/linkstream-lab/tgengine.git
cd tgengine
python -m pip install .
tgengine train dygformer/uci training.epochs=1 training.result_dir=runs/uci
```

这条命令在 CUDA 上用 UCI 数据训练一轮 DyGFormer，报告链路预测的平均精度（AP），并写入 `runs/uci/result.json`。缺少的数据会下载到 `datasets/`。已有数据时，可在训练命令末尾加上 `data.root=/path/to/datasets`。安装包自带预设，以后可以在任意目录启动训练。

## 选择模型和配置

| 需求 | 入口 |
|---|---|
| 查找可训练模型和预设 | `tgengine list-models` 和 `tgengine list-configs` |
| 在 Wikipedia 上比较架构 | 运行 `tgengine train graphmixer/wikipedia`，或换成 `freedyg/wikipedia`、`tgn/wikipedia`、`dygformer/wikipedia`。 |
| 训练状态空间模型 | `tgengine train dygmamba/tgbl-comment`。加速路径需要与 CUDA 匹配的 [mamba-ssm](https://github.com/state-spaces/mamba)。 |
| 自定义实验配置 | 运行 `tgengine show-config dygformer/uci > my-run.yaml`，修改后运行 `tgengine train my-run.yaml`。 |
| 接入新架构 | 用 `GatherSpec` 声明所需历史和特征，通过 `forward` 处理 `PreparedBatch`。[模型开发指南](docs/adding_models.md) |

Python 入口也接受同一套预设和覆盖参数。

```python
from tgengine.run import train_from_yaml

metrics = train_from_yaml("dygformer/uci", overrides=["training.epochs=1"])
```

## GPU 执行与验收

强烈推荐在 NVIDIA GPU 上验收训练改动并衡量性能。TGEngine 提供因果邻居采样、精确时间窗统计、共现计数、流式历史更新和历史负采样的 GPU 算子。Mamba 使用上游 CUDA 扩展。[时间窗与采样 API](docs/api_reference.md#time-window-queries) · [GPU 验收命令](CONTRIBUTING.md#gpu-acceptance)

## 边特征放不进显存时怎样训练

时序索引和边特征表可以放在不同设备上。自动放置会先预留训练显存，余量足够时把特征表放进 GPU。表放在主存时，引擎按批读取需要的行，调度器可以把下一批的数据准备和上传与当前批次的 GPU 计算并行。[特征存储、INT8 缩放与 BF16 训练](docs/getting_started.md#large-histories-int8-edge-features-and-bf16)

在 RTX 4080 上，两层 FP32 DyGMamba 使用完整的 tgbl-comment 图（4431 万次交互），128 维 INT8 边特征放在主存。每批 200 个事件，历史长度为 256 时，热身后**同步准备的单步耗时中位数为 19.58 ms，固定预取为 18.16 ms**。每次计时覆盖连续 64 步，包含优化器更新。[成对运行结果与 profiler 数据](benchmarks/results/tgbl-comment-training-io-4080.json)

## DyGFormer 性能对照

以下是 RTX 4080 上每轮训练的用时。批大小为 200，按表中历史长度与 DyGLib 对齐了比较配置。[硬件、超参数与耗时分解](docs/performance_report.md)

| 数据集 | 历史长度 | TGEngine | DyGLib |
|---|---:|---:|---:|
| Wikipedia | 32 | 17.3 秒 | 25.4 秒 |
| Reddit | 64 | 86.2 秒 | 134.8 秒 |
| LastFM | 512 | 153.2 秒 | 205.8 秒 |

## 项目资料

[数据格式与评估](docs/getting_started.md) · [工程架构](ARCHITECTURE.md) · [API 参考](docs/api_reference.md) · [示例](examples)

[讨论区](https://github.com/linkstream-lab/tgengine/discussions) · [贡献指南](CONTRIBUTING.md) · [报告安全问题](SECURITY.md) · [软件引用](CITATION.cff) · [MIT 许可证](LICENSE)
