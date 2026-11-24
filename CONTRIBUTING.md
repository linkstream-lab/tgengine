# Contributing to TGEngine

Use GitHub issues for reproducible bugs and feature proposals. For training errors, include the TGEngine and PyTorch versions, device model, dataset format, smallest failing configuration and traceback. Use a synthetic event stream when the dataset is private. Report security issues through [private vulnerability reporting](SECURITY.md).

## Development

Install a compatible PyTorch build, then install a development checkout in a virtual environment.

```bash
git clone https://github.com/linkstream-lab/tgengine.git
cd tgengine
python -m pip install -e '.[dev]'
python -m pytest tests/test_training_entrypoints.py tests/test_edge_feature_encoding.py
```

For model contributions, follow the [model guide](docs/adding_models.md). For sampling and feature changes, include a regression case covering event order, equal timestamps and padding where relevant. For performance changes, report the hardware, batch size, history length, precision and warmed throughput for the same workload before and after the change. See the [performance report](docs/performance_report.md) for profiling commands.

Open a pull request describing the user-visible change and how you tested it. The package workflow builds the source distribution, builds a wheel from it, and exercises that wheel from outside the checkout.
