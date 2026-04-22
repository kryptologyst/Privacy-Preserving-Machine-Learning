"""Logging utilities for privacy-preserving ML."""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[str] = None,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """Set up logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_dir: Directory to save log files.
        log_file: Name of the log file (without extension).
        format_string: Custom format string for log messages.
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    # Create log directory if specified
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
    
    # Default format string
    if format_string is None:
        format_string = (
            "%(asctime)s - %(name)s - %(levelname)s - "
            "[%(filename)s:%(lineno)d] - %(message)s"
        )
    
    # Create formatter
    formatter = logging.Formatter(format_string)
    
    # Get root logger
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log directory specified)
    if log_dir and log_file:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"{log_file}_{timestamp}.log"
        log_filepath = Path(log_dir) / log_filename
        
        file_handler = logging.FileHandler(log_filepath)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.info(f"Logging to file: {log_filepath}")
    
    # Set specific logger levels for noisy libraries
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    
    logger.info(f"Logging initialized with level: {level}")
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the given name.
    
    Args:
        name: Name of the logger.
        
    Returns:
        logging.Logger: Logger instance.
    """
    return logging.getLogger(name)


class PrivacyLogger:
    """Specialized logger for privacy-related events."""
    
    def __init__(self, name: str = "privacy"):
        self.logger = get_logger(name)
    
    def log_privacy_budget(self, epsilon: float, delta: float, method: str) -> None:
        """Log privacy budget consumption.
        
        Args:
            epsilon: Privacy parameter epsilon.
            delta: Privacy parameter delta.
            method: Method that consumed the budget.
        """
        self.logger.info(
            f"Privacy budget consumed - ε={epsilon:.4f}, δ={delta:.2e}, method={method}"
        )
    
    def log_data_access(self, operation: str, data_type: str, n_samples: int) -> None:
        """Log data access events.
        
        Args:
            operation: Type of operation (read, write, process).
            data_type: Type of data accessed.
            n_samples: Number of samples accessed.
        """
        self.logger.info(
            f"Data access - operation={operation}, type={data_type}, samples={n_samples}"
        )
    
    def log_model_training(self, model_type: str, privacy_enabled: bool, **kwargs) -> None:
        """Log model training events.
        
        Args:
            model_type: Type of model being trained.
            privacy_enabled: Whether privacy mechanisms are enabled.
            **kwargs: Additional training parameters.
        """
        privacy_status = "enabled" if privacy_enabled else "disabled"
        self.logger.info(
            f"Model training - type={model_type}, privacy={privacy_status}, "
            f"params={kwargs}"
        )
    
    def log_evaluation(self, metric: str, value: float, privacy_impact: bool = False) -> None:
        """Log evaluation results.
        
        Args:
            metric: Name of the metric.
            value: Metric value.
            privacy_impact: Whether this metric has privacy implications.
        """
        privacy_note = " (privacy-sensitive)" if privacy_impact else ""
        self.logger.info(f"Evaluation - {metric}={value:.4f}{privacy_note}")
