"""
src/nlp/check_env.py

Environment check for Phase 2 NLP dependencies and HuggingFace cache access.
"""

import os
import platform
import tempfile
from pathlib import Path

from config.settings import HF_CACHE_DIR, NLP_DEVICE
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _is_dir_writable(path: Path) -> bool:
    """Verify write access by creating and deleting a temporary probe file."""
    # os.access() is unreliable across mounts/ACLs and fails if the directory does not exist yet.
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, prefix=".write_test_", delete=True):
            pass
        return True
    except OSError as exc:
        logger.warning("HF_CACHE_DIR %s is not writable: %s", path, exc)
        return False


def collect_env_info() -> dict[str, object]:
    """Collect Python, PyTorch, Transformers, and HF cache status without downloading models."""
    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cpu_threads = torch.get_num_threads()
    except ImportError as exc:
        logger.warning("torch import failed: %s", exc)
        torch_version = "not installed"
        cuda_available = False
        cpu_threads = os.cpu_count() or 0

    try:
        import transformers

        transformers_version = transformers.__version__
    except ImportError as exc:
        logger.warning("transformers import failed: %s", exc)
        transformers_version = "not installed"

    if NLP_DEVICE.lower() == "cuda" and not cuda_available:
        logger.warning("NLP_DEVICE is 'cuda', but CUDA is not available on this host")

    hf_writable = _is_dir_writable(HF_CACHE_DIR)
    info = {
        "python_version": platform.python_version(),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cpu_threads": cpu_threads,
        "transformers_version": transformers_version,
        "nlp_device": NLP_DEVICE,
        "hf_cache_dir": str(HF_CACHE_DIR),
        "hf_cache_writable": hf_writable,
    }
    logger.info("NLP environment check completed: %s", info)
    return info


if __name__ == "__main__":
    env_info = collect_env_info()
    print(f"Python version      : {env_info['python_version']}")
    print(f"Torch version       : {env_info['torch_version']}")
    print(f"CUDA available      : {env_info['cuda_available']}")
    print(f"CPU thread count    : {env_info['cpu_threads']}")
    print(f"Transformers version: {env_info['transformers_version']}")
    print(f"NLP_DEVICE          : {env_info['nlp_device']}")
    print(f"HF_CACHE_DIR        : {env_info['hf_cache_dir']} (writable={env_info['hf_cache_writable']})")
