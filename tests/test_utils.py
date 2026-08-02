"""Unit tests for utils module."""

import numpy as np
import torch
from patient_stratification.utils import get_device, set_seeds, setup_logging


def test_set_seeds():
    """Verify that set_seeds results in deterministic numpy generation."""
    set_seeds(123)
    val1 = np.random.rand()

    set_seeds(123)
    val2 = np.random.rand()

    assert val1 == val2


def test_setup_logging(tmp_path):
    """Verify that logging sets up directories and writes messages to log files."""
    logger = setup_logging(str(tmp_path))
    assert logger is not None

    log_file = tmp_path / "logs" / "pipeline.log"
    assert log_file.exists()

    test_message = "Test message for RA pipeline logging."
    logger.info(test_message)

    # Flush file handlers
    for h in logger.handlers:
        h.flush()

    with open(log_file, "r", encoding="utf-8") as f:
        log_content = f.read()

    assert test_message in log_content


def test_get_device():
    """Verify device string resolution."""
    dev = get_device("cpu")
    assert isinstance(dev, torch.device)
    assert dev.type == "cpu"

    dev_default = get_device("unknown_device_type")
    assert dev_default.type == "cpu"
