"""
Logging utilities
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str = "FederatedLearning",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """
    Setup logger with file and console handlers

    Args:
        name: Logger name
        log_file: Path to log file (if None, only console logging)
        level: Logging level
        console: Whether to log to console

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers
    logger.handlers = []

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if log_file is not None:
        # Create directory if it doesn't exist
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_experiment_logger(
    experiment_name: str,
    log_dir: str = "logs",
    level: int = logging.INFO
) -> logging.Logger:
    """
    Get logger for an experiment with timestamp

    Args:
        experiment_name: Name of the experiment
        log_dir: Directory to save logs
        level: Logging level

    Returns:
        Configured logger
    """
    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Create log file with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_path / f"{experiment_name}_{timestamp}.log"

    return setup_logger(
        name=experiment_name,
        log_file=str(log_file),
        level=level
    )


class TensorboardLogger:
    """
    Logger for TensorBoard
    """

    def __init__(self, log_dir: str):
        """
        Args:
            log_dir: Directory for TensorBoard logs
        """
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)
            self.enabled = True
        except ImportError:
            print("TensorBoard not available. Install with: pip install tensorboard")
            self.enabled = False

    def log_scalar(self, tag: str, value: float, step: int):
        """Log a scalar value"""
        if self.enabled:
            self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag: str, tag_value_dict: dict, step: int):
        """Log multiple scalar values"""
        if self.enabled:
            self.writer.add_scalars(main_tag, tag_value_dict, step)

    def log_histogram(self, tag: str, values, step: int):
        """Log a histogram"""
        if self.enabled:
            self.writer.add_histogram(tag, values, step)

    def close(self):
        """Close the writer"""
        if self.enabled:
            self.writer.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class ProgressLogger:
    """
    Simple progress logger
    """

    def __init__(self, total: int, desc: str = "Progress"):
        """
        Args:
            total: Total number of iterations
            desc: Description
        """
        self.total = total
        self.desc = desc
        self.current = 0

    def update(self, n: int = 1):
        """Update progress"""
        self.current += n
        percentage = (self.current / self.total) * 100
        print(f"\r{self.desc}: {self.current}/{self.total} ({percentage:.1f}%)", end="")

    def close(self):
        """Close progress logger"""
        print()  # New line

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
