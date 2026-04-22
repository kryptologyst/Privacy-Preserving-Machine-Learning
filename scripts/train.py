#!/usr/bin/env python3
"""Training script for privacy-preserving machine learning."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.synthetic import SyntheticDataGenerator
from data.loaders import DataLoader as PPMLDataLoader
from models.base_models import MLP, PrivacyPreservingModel
from models.differential_privacy import DPTrainer
from models.federated_learning import FederatedTrainer
from eval.metrics import ModelEvaluator
from eval.privacy_utility import PrivacyUtilityAnalyzer
from utils.device import get_device, set_seed
from utils.config import load_config, create_default_config
from utils.logging import setup_logging


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train privacy-preserving ML models")
    parser.add_argument("--config", type=str, default="configs/default.yaml", 
                       help="Path to configuration file")
    parser.add_argument("--output-dir", type=str, default="outputs", 
                       help="Output directory for results")
    parser.add_argument("--verbose", action="store_true", 
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"Configuration file not found: {args.config}")
        print("Using default configuration...")
        config = create_default_config()
    
    # Set up logging
    log_level = "DEBUG" if args.verbose else config.logging.level
    logger = setup_logging(level=log_level, log_dir=config.logging.log_dir)
    
    # Set random seed
    set_seed(config.data.random_seed)
    
    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Generate synthetic data
        logger.info("Generating synthetic data...")
        generator = SyntheticDataGenerator(random_seed=config.data.random_seed)
        
        if config.data.dataset_type == "classification":
            X, y, metadata = generator.generate_classification_data(
                n_samples=config.data.n_samples,
                n_features=config.data.n_features,
                n_classes=config.data.n_classes
            )
        elif config.data.dataset_type == "regression":
            X, y, metadata = generator.generate_regression_data(
                n_samples=config.data.n_samples,
                n_features=config.data.n_features
            )
        elif config.data.dataset_type == "medical":
            X, y, metadata = generator.generate_medical_data(
                n_samples=config.data.n_samples
            )
        elif config.data.dataset_type == "financial":
            X, y, metadata = generator.generate_financial_data(
                n_samples=config.data.n_samples
            )
        else:
            raise ValueError(f"Unknown dataset type: {config.data.dataset_type}")
        
        logger.info(f"Generated {len(X)} samples with {X.shape[1]} features")
        
        # Create data splits
        data_loader = PPMLDataLoader(
            anonymize_pii=config.data.anonymize_pii,
            pii_salt=config.data.pii_salt,
            random_seed=config.data.random_seed
        )
        
        splits = data_loader.create_splits(
            X, y, metadata,
            train_ratio=config.data.train_ratio,
            val_ratio=config.data.val_ratio,
            test_ratio=config.data.test_ratio
        )
        
        # Create data loaders
        dataloaders = data_loader.create_torch_dataloaders(
            splits, batch_size=config.training.batch_size
        )
        
        # Create model
        if config.model.type == "mlp":
            model = MLP(
                input_size=config.model.input_size,
                hidden_sizes=config.model.hidden_sizes,
                output_size=config.model.output_size,
                dropout=config.model.dropout,
                activation=config.model.activation,
                batch_norm=config.model.batch_norm
            )
        else:
            raise ValueError(f"Unknown model type: {config.model.type}")
        
        model = model.to(device)
        logger.info(f"Created model with {model.get_model_size()} parameters")
        
        # Train model
        if config.privacy.enabled:
            if config.privacy.method in ["differential_privacy", "both"]:
                logger.info("Training with differential privacy...")
                
                # Set up DP training
                import torch.optim as optim
                import torch.nn as nn
                
                optimizer = optim.SGD(model.parameters(), lr=config.training.learning_rate)
                criterion = nn.CrossEntropyLoss() if config.data.n_classes > 2 else nn.BCEWithLogitsLoss()
                
                dp_trainer = DPTrainer(
                    model=model,
                    optimizer=optimizer,
                    data_loader=dataloaders["train"],
                    noise_multiplier=config.privacy.differential_privacy.noise_multiplier,
                    max_grad_norm=config.privacy.differential_privacy.max_grad_norm,
                    target_epsilon=config.privacy.differential_privacy.target_epsilon,
                    target_delta=config.privacy.differential_privacy.delta,
                    device=device
                )
                
                # Training loop
                for epoch in range(config.training.n_epochs):
                    metrics = dp_trainer.train_epoch(criterion, epoch, verbose=True)
                    
                    if dp_trainer.is_privacy_budget_exceeded():
                        logger.warning(f"Privacy budget exceeded at epoch {epoch}")
                        break
                
                # Get privacy budget
                privacy_budget = dp_trainer.get_privacy_budget()
                logger.info(f"Final privacy budget: ε={privacy_budget['epsilon']:.4f}, δ={privacy_budget['delta']:.2e}")
            
            if config.privacy.method in ["federated_learning", "both"]:
                logger.info("Training with federated learning...")
                
                # Create client data loaders (simplified)
                client_data_loaders = [dataloaders["train"]] * config.privacy.federated_learning.n_clients
                
                federated_trainer = FederatedTrainer(
                    global_model=model,
                    n_clients=config.privacy.federated_learning.n_clients,
                    client_fraction=config.privacy.federated_learning.client_fraction,
                    local_epochs=config.privacy.federated_learning.local_epochs,
                    aggregation_method=config.privacy.federated_learning.aggregation,
                    device=device
                )
                
                federated_trainer.setup_clients(client_data_loaders, config.training.learning_rate)
                
                # Training rounds
                for round_num in range(config.privacy.federated_learning.communication_rounds):
                    metrics = federated_trainer.train_round(round_num, criterion, verbose=True)
                
                # Get training history
                training_history = federated_trainer.get_training_history()
                logger.info(f"Federated learning completed {len(training_history['round'])} rounds")
        
        else:
            # Standard training
            logger.info("Training with standard methods...")
            
            import torch.optim as optim
            import torch.nn as nn
            
            optimizer = optim.SGD(model.parameters(), lr=config.training.learning_rate)
            criterion = nn.CrossEntropyLoss() if config.data.n_classes > 2 else nn.BCEWithLogitsLoss()
            
            model.train()
            for epoch in range(config.training.n_epochs):
                epoch_loss = 0.0
                for batch_x, batch_y in dataloaders["train"]:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    
                    optimizer.zero_grad()
                    output = model(batch_x)
                    loss = criterion(output, batch_y)
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                
                logger.info(f"Epoch {epoch+1}/{config.training.n_epochs}, Loss: {epoch_loss/len(dataloaders['train']):.4f}")
        
        # Evaluate model
        logger.info("Evaluating model...")
        evaluator = ModelEvaluator(device=device)
        
        # Prepare privacy info for evaluation
        privacy_info = {}
        if config.privacy.enabled and config.privacy.method in ["differential_privacy", "both"]:
            privacy_info["differential_privacy"] = {
                "epsilon": privacy_budget["epsilon"],
                "delta": privacy_budget["delta"],
                "noise_multiplier": config.privacy.differential_privacy.noise_multiplier,
                "max_grad_norm": config.privacy.differential_privacy.max_grad_norm,
                "n_samples": config.data.n_samples,
                "n_epochs": config.training.n_epochs,
            }
        
        evaluation_results = evaluator.evaluate_model(
            model, dataloaders["test"], criterion, privacy_info
        )
        
        # Generate evaluation report
        report = evaluator.generate_evaluation_report(evaluation_results, "Privacy-Preserving Model")
        logger.info("Evaluation completed")
        
        # Save results
        if config.logging.save_models:
            model_path = output_dir / "model.pth"
            torch.save(model.state_dict(), model_path)
            logger.info(f"Model saved to {model_path}")
        
        if config.logging.save_artifacts:
            # Save evaluation results
            import json
            results_path = output_dir / "evaluation_results.json"
            with open(results_path, 'w') as f:
                json.dump(evaluation_results, f, indent=2, default=str)
            logger.info(f"Evaluation results saved to {results_path}")
            
            # Save report
            report_path = output_dir / "evaluation_report.txt"
            with open(report_path, 'w') as f:
                f.write(report)
            logger.info(f"Evaluation report saved to {report_path}")
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
