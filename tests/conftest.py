import pytest
import torch

from tgengine.core import kernels
from tgengine.utils.mamba_env import setup_mamba_env


def pytest_addoption(parser):
    parser.addoption("--require-gpu-kernels", action="store_true",
                     help="Require a CUDA device, the native TGEngine extension, and Triton.")


def pytest_collection_modifyitems(config, items):
    setup_mamba_env()
    if config.getoption("--require-gpu-kernels"):
        if not torch.cuda.is_available():
            raise pytest.UsageError("GPU kernel acceptance requires a CUDA device.")
        kernels._ensure_cuda_ext()
        if not kernels.HAS_CUDA_EXT:
            raise pytest.UsageError("GPU kernel acceptance requires the tgengine_cuda extension.")
        if not kernels.HAS_TRITON:
            raise pytest.UsageError("GPU kernel acceptance requires Triton.")
