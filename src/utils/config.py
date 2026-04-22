"""Configuration management utilities."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from omegaconf import OmegaConf


def load_config(config_path: str, overrides: Optional[Dict[str, Any]] = None) -> OmegaConf:
    """Load configuration from YAML file with optional overrides.
    
    Args:
        config_path: Path to the configuration file.
        overrides: Optional dictionary of configuration overrides.
        
    Returns:
        OmegaConf: Loaded configuration object.
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    # Load base configuration
    config = OmegaConf.load(config_path)
    
    # Apply overrides if provided
    if overrides:
        override_config = OmegaConf.create(overrides)
        config = OmegaConf.merge(config, override_config)
    
    return config


def save_config(config: OmegaConf, output_path: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration object to save.
        output_path: Path where to save the configuration.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        OmegaConf.save(config, f)


def get_config_path(config_name: str) -> str:
    """Get the full path to a configuration file.
    
    Args:
        config_name: Name of the configuration file (without extension).
        
    Returns:
        str: Full path to the configuration file.
    """
    project_root = Path(__file__).parent.parent.parent
    config_path = project_root / "configs" / f"{config_name}.yaml"
    return str(config_path)


def create_default_config() -> OmegaConf:
    """Create a default configuration for privacy-preserving ML.
    
    Returns:
        OmegaConf: Default configuration object.
    """
    config = OmegaConf.create({
        "data": {
            "dataset": "synthetic",
            "n_samples": 1000,
            "n_features": 10,
            "n_classes": 2,
            "train_ratio": 0.7,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "random_seed": 42,
        },
        "model": {
            "type": "mlp",
            "hidden_sizes": [64, 32],
            "dropout": 0.1,
            "activation": "relu",
        },
        "training": {
            "batch_size": 32,
            "learning_rate": 0.001,
            "n_epochs": 10,
            "early_stopping_patience": 5,
        },
        "privacy": {
            "enabled": True,
            "epsilon": 1.0,
            "delta": 1e-5,
            "noise_multiplier": 1.0,
            "max_grad_norm": 1.0,
            "target_epsilon": 1.0,
        },
        "federated": {
            "enabled": False,
            "n_clients": 10,
            "client_fraction": 0.1,
            "local_epochs": 1,
            "aggregation": "fedavg",
        },
        "evaluation": {
            "metrics": ["accuracy", "auc", "privacy_risk"],
            "membership_inference": True,
            "privacy_utility_analysis": True,
        },
        "logging": {
            "level": "INFO",
            "log_dir": "logs",
            "save_models": True,
            "save_artifacts": True,
        },
        "device": {
            "auto_detect": True,
            "device_type": "auto",  # auto, cuda, mps, cpu
        },
    })
    
    return config
