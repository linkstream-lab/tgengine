# Contributing to TGEngine

Use English in issues, discussions and pull requests so everyone can follow the technical decisions. A short example is often enough. We welcome contributors of any English proficiency. Please read the [code of conduct](CODE_OF_CONDUCT.md).

## Where to start

| If you want to… | Start here |
|---|---|
| Ask how something works or get help with a configuration | [Q&A](https://github.com/linkstream-lab/tgengine/discussions/categories/q-a) |
| Explore a research idea or a design with open questions | [Ideas](https://github.com/linkstream-lab/tgengine/discussions/categories/ideas) |
| Report incorrect behavior, a slowdown, or a concrete feature request | [Issue templates](https://github.com/linkstream-lab/tgengine/issues/new/choose) |
| Report a vulnerability or a conduct concern | [Security reporting](SECURITY.md) or [conduct reporting](CODE_OF_CONDUCT.md#reporting-and-response) |

## Set up a checkout

The repository is currently private and uses branches in the main repository for collaboration. Contributors need write access to push a branch. If you have read access, contact an organization owner for access before pushing.

Install a compatible PyTorch build in a virtual environment, then run the following commands with your authenticated Git account.

```bash
git clone https://github.com/linkstream-lab/tgengine.git
cd tgengine
git switch -c fix/neighbor-padding
python -m pip install -e '.[dev]'
python -m pytest -q tests/test_training_entrypoints.py tests/test_edge_feature_encoding.py
```

Choose a branch name that describes your change. For a model contribution, start with the [model guide](docs/adding_models.md). When changing sampling or feature handling, include a regression test that covers the affected event order, timestamps or padding. For a speedup, compare warmed training steps on the same hardware, inputs and precision. [Benchmark methodology and profiling commands](docs/performance_report.md)

## Submit your change

1. Run the tests that exercise your change. For a GPU-specific fix, include the GPU model, software versions and the result on that device.
2. Check your diff, commit your changes, and run `git push -u origin HEAD`.
3. Open a pull request against `main`. Describe the change, list the checks you ran, and link any related issue or discussion. A small fix can go straight to a pull request.

The Package workflow builds a wheel from the source distribution, installs it outside the checkout, and runs training-entry-point and data-loading tests. Its CPU jobs cover the minimum supported PyTorch version, the release used in our GPU acceptance run, and the latest stable CPU wheel available for the test interpreter. Maintainers review these results alongside any GPU measurements supplied with the change.
