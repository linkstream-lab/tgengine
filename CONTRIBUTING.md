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

Install a CUDA-enabled PyTorch build for your NVIDIA GPU in a virtual environment, then run the following commands with your authenticated Git account.

```bash
git clone https://github.com/linkstream-lab/tgengine.git
cd tgengine
git switch -c fix/neighbor-padding
python -m pip install -e '.[dev]'
```

Choose a branch name that describes your change. For a model contribution, see the [model guide](docs/adding_models.md).

## GPU acceptance

We strongly recommend validating training and data-pipeline changes on an NVIDIA GPU. Start with a preset that exercises your change. For a first run, DyGFormer on UCI processes real temporal edges and reports validation and test AP in one epoch.

```bash
python -c "import torch; print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)"
tgengine train dygformer/uci training.device=cuda training.epochs=1 training.result_dir=runs/uci
```

For changes to native sampling or Triton kernels, install a matching CUDA toolkit, host compiler, Ninja and Triton. Run the kernel comparisons from the checkout. The option below fails the run if CUDA, the native extension or Triton is unavailable.

```bash
python -m pytest -q --require-gpu-kernels tests/test_cuda_kernels.py tests/test_triton_kernel.py \
  tests/test_native_window_aggregates.py tests/test_time_windows.py tests/test_stream_kernels.py tests/test_multi_historical.py \
  tests/test_model_multi_negatives.py tests/test_pair_multi_negatives.py
```

For a performance claim, compare the same warmed batches on the same GPU with the same precision and feature placement. Report batch size, history length, throughput or milliseconds per step, peak GPU memory and a correctness check. Use unprofiled timings for the comparison. A short Nsight Systems trace can show whether the GPU is waiting for the next batch. [Measurement examples](docs/performance.md)

## Preview or host the user docs

From the checkout, install the documentation tools in a separate virtual environment. The site builds independently of PyTorch.

```bash
python -m pip install -r requirements-docs.txt
python -m mkdocs serve
```

Open the localhost address printed by MkDocs to preview edits. Run `python -m mkdocs build --strict` for a production build. Serve the contents of `build/docs/` at the root or a subpath of a static HTTP host. Search uses the bundled index. Match the host's access controls to the intended audience before deployment.

The [Documentation workflow](https://github.com/linkstream-lab/tgengine/actions/workflows/docs.yml) builds the same site and attaches it as `tgengine-docs` for repository readers. The [online guide](docs/index.md) also renders directly on GitHub. The site includes source pages listed in the navigation, the configured stylesheet and evidence files listed in [mkdocs.yml](mkdocs.yml). Keep machine identifiers, account names and local paths out of published material.

To update the performance tables, export the archived trials with `python benchmarks/export_docs_evidence.py` and check them with `--check`. Add `--plot` to regenerate the figure in an environment with Matplotlib installed.

## Submit your change

1. Report which checks you ran. For training changes, include the preset or command, GPU model, PyTorch/CUDA versions and observed result. If GPU validation is pending, say so in the PR.
2. Check your diff, commit your changes, and run `git push -u origin HEAD`.
3. Open a pull request against `main`. Describe the change, list the checks you ran, and link any related issue or discussion. A small fix can go straight to a pull request.

The hosted Package workflow checks wheel installation, Python/PyTorch compatibility and portable regression tests. Include the GPU acceptance evidence in the pull request so reviewers can assess the training path actually used.
