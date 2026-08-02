"""Helper utility functions for patient stratification."""

import logging
import os
import random
from pathlib import Path
import numpy as np
import torch


def set_seeds(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def setup_logging(output_dir: str = "outputs") -> logging.Logger:
    """Set up loggers to output to the console and to a file in outputs/logs.

    Args:
        output_dir: Root directory for output logs.

    Returns:
        logging.Logger: Configured logger object.
    """
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline.log"

    logger = logging.getLogger("patient_stratification")
    logger.setLevel(logging.INFO)

    # Prevent duplicating logs when setup_logging is called multiple times
    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console Handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File Handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


def get_device(device_name: str = "cpu") -> torch.device:
    """Get the appropriate PyTorch device.

    Args:
        device_name: Preferred device string ('cpu', 'cuda', 'mps').

    Returns:
        torch.device: Resolved PyTorch device.
    """
    name = device_name.lower()
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
