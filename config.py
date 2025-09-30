"""
Configuration file for Adaptive Weighted Loss for Sequential Recommendations.

This module contains all configuration parameters, hyperparameters, and settings
for the experiments and model training.

Author: Akshay Mittal, Vinay Venkatesh
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ModelConfig:
    """Configuration for model architecture and training."""
    
    # Model architecture
    embed_dim: int = 256
    num_layers: int = 4
    num_heads: int = 8
    ff_dim: int = 1024
    sequence_length: int = 100
    dropout: float = 0.1
    
    # Training parameters
    epochs: int = 10
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    
    # Loss function parameters
    neg_items_per_pos: int = 100
    fixed_weight: float = 2.0
    
    # Device configuration
    device: str = "auto"  # "auto", "cuda", "cpu"
    
    # Data parameters
    min_user_interactions: int = 5
    min_power_user_interactions: int = 100
    data_subset: Optional[int] = None  # None for full dataset, int for subset


@dataclass
class DataConfig:
    """Configuration for data processing and paths."""
    
    # Data paths
    data_path: str = "data"
    ratings_file: str = "ratings.csv"
    movies_file: str = "movies.csv"
    
    # Output paths
    results_path: str = "results"
    models_path: str = "models"
    logs_path: str = "logs"
    
    # Test domains
    test_domains: List[str] = None
    
    def __post_init__(self):
        if self.test_domains is None:
            self.test_domains = ["Horror", "Film-Noir"]
        
        # Create directories if they don't exist
        for path in [self.data_path, self.results_path, self.models_path, self.logs_path]:
            os.makedirs(path, exist_ok=True)


@dataclass
class ExperimentConfig:
    """Configuration for experiments and evaluation."""
    
    # Evaluation metrics
    k_values: List[int] = None
    
    # Reproducibility
    random_seed: int = 42
    
    # Logging
    log_level: str = "INFO"
    save_models: bool = True
    save_results: bool = True
    
    # Experiment tracking
    experiment_name: str = "adaptive_weighted_loss"
    run_name: Optional[str] = None
    
    def __post_init__(self):
        if self.k_values is None:
            self.k_values = [5, 10, 20]
        
        if self.run_name is None:
            from datetime import datetime
            self.run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


# Default configurations
DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_DATA_CONFIG = DataConfig()
DEFAULT_EXPERIMENT_CONFIG = ExperimentConfig()


# Domain-specific configurations
DOMAIN_CONFIGS = {
    "Horror": {
        "min_interactions": 50,
        "weight_multiplier": 2.0,
        "description": "Dense domain with moderate sparsity"
    },
    "Film-Noir": {
        "min_interactions": 20,
        "weight_multiplier": 5.0,
        "description": "Sparse domain with high sparsity"
    },
    "Documentary": {
        "min_interactions": 30,
        "weight_multiplier": 3.0,
        "description": "Moderately sparse domain"
    }
}


# Model comparison configurations
MODEL_COMPARISONS = {
    "generic": {
        "name": "Generic Model",
        "description": "Standard PinnerFormer with uniform loss",
        "domain_weights": None,
        "fixed_weight": None
    },
    "fixed_weight": {
        "name": "Fixed-Weight Model",
        "description": "PinnerFormerLite with fixed domain weighting",
        "domain_weights": None,
        "fixed_weight": 2.0
    },
    "dynamic_weight": {
        "name": "Dynamic-Weight Model",
        "description": "Proposed adaptive weighting based on domain sparsity",
        "domain_weights": "auto",  # Will be calculated from data
        "fixed_weight": None
    }
}


def get_config_from_args(args) -> tuple[ModelConfig, DataConfig, ExperimentConfig]:
    """
    Create configuration objects from command line arguments.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        tuple: (model_config, data_config, experiment_config)
    """
    model_config = ModelConfig(
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ff_dim=args.ff_dim,
        sequence_length=args.sequence_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        fixed_weight=args.fixed_weight,
        device=args.device,
        data_subset=args.data_subset
    )
    
    data_config = DataConfig(
        data_path=args.data_path
    )
    
    experiment_config = ExperimentConfig(
        experiment_name=f"adaptive_weighted_loss_{args.epochs}epochs"
    )
    
    return model_config, data_config, experiment_config


def print_config(model_config: ModelConfig, data_config: DataConfig, experiment_config: ExperimentConfig):
    """Print configuration summary."""
    print("=" * 60)
    print("EXPERIMENT CONFIGURATION")
    print("=" * 60)
    
    print(f"Experiment: {experiment_config.experiment_name}")
    print(f"Run: {experiment_config.run_name}")
    print(f"Random Seed: {experiment_config.random_seed}")
    
    print("\nModel Configuration:")
    print(f"  Embedding Dimension: {model_config.embed_dim}")
    print(f"  Transformer Layers: {model_config.num_layers}")
    print(f"  Attention Heads: {model_config.num_heads}")
    print(f"  Feed-forward Dimension: {model_config.ff_dim}")
    print(f"  Sequence Length: {model_config.sequence_length}")
    
    print("\nTraining Configuration:")
    print(f"  Epochs: {model_config.epochs}")
    print(f"  Batch Size: {model_config.batch_size}")
    print(f"  Learning Rate: {model_config.learning_rate}")
    print(f"  Device: {model_config.device}")
    
    print("\nData Configuration:")
    print(f"  Data Path: {data_config.data_path}")
    print(f"  Test Domains: {data_config.test_domains}")
    print(f"  Data Subset: {model_config.data_subset}")
    
    print("=" * 60)
