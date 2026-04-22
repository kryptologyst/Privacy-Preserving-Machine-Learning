#!/usr/bin/env python3
"""Evaluation script for privacy-preserving machine learning."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.base_models import MLP
from models.membership_inference import MembershipInferenceAttack
from eval.metrics import ModelEvaluator, PrivacyMetrics
from eval.privacy_utility import PrivacyUtilityAnalyzer
from utils.device import get_device, set_seed
from utils.config import load_config
from utils.logging import setup_logging
import torch
import torch.nn as nn


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate privacy-preserving ML models")
    parser.add_argument("--model-path", type=str, required=True, 
                       help="Path to trained model")
    parser.add_argument("--config", type=str, default="configs/default.yaml", 
                       help="Path to configuration file")
    parser.add_argument("--output-dir", type=str, default="outputs", 
                       help="Output directory for results")
    parser.add_argument("--verbose", action="store_true", 
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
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
        # Load model
        logger.info(f"Loading model from {args.model_path}")
        model = MLP(
            input_size=config.model.input_size,
            hidden_sizes=config.model.hidden_sizes,
            output_size=config.model.output_size,
            dropout=config.model.dropout,
            activation=config.model.activation,
            batch_norm=config.model.batch_norm
        )
        
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model = model.to(device)
        model.eval()
        
        logger.info(f"Model loaded with {model.get_model_size()} parameters")
        
        # Generate test data
        logger.info("Generating test data...")
        from data.synthetic import SyntheticDataGenerator
        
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
        else:
            raise ValueError(f"Unknown dataset type: {config.data.dataset_type}")
        
        # Create test data loader
        from torch.utils.data import DataLoader, TensorDataset
        
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y)
        test_dataset = TensorDataset(X_tensor, y_tensor)
        test_loader = DataLoader(test_dataset, batch_size=config.training.batch_size, shuffle=False)
        
        # Standard model evaluation
        logger.info("Performing standard model evaluation...")
        evaluator = ModelEvaluator(device=device)
        criterion = nn.CrossEntropyLoss() if config.data.n_classes > 2 else nn.BCEWithLogitsLoss()
        
        evaluation_results = evaluator.evaluate_model(model, test_loader, criterion)
        
        # Generate evaluation report
        report = evaluator.generate_evaluation_report(evaluation_results, "Privacy-Preserving Model")
        logger.info("Standard evaluation completed")
        
        # Privacy analysis
        if config.evaluation.membership_inference:
            logger.info("Performing membership inference attack...")
            
            # Split data for attack
            n_samples = len(X)
            member_indices = torch.randperm(n_samples)[:n_samples//2]
            non_member_indices = torch.randperm(n_samples)[n_samples//2:]
            
            member_data = TensorDataset(X_tensor[member_indices], y_tensor[member_indices])
            non_member_data = TensorDataset(X_tensor[non_member_indices], y_tensor[non_member_indices])
            
            member_loader = DataLoader(member_data, batch_size=config.training.batch_size)
            non_member_loader = DataLoader(non_member_data, batch_size=config.training.batch_size)
            
            # Perform attack
            attack = MembershipInferenceAttack(model, device=device)
            attack_results = attack.evaluate_privacy_risk(member_loader, non_member_loader)
            
            # Generate privacy report
            privacy_report = attack.generate_privacy_report(attack_results)
            logger.info("Membership inference attack completed")
            
            # Add privacy results to evaluation
            evaluation_results["privacy"] = {
                "membership_inference": attack_results
            }
        
        # Privacy-utility analysis
        if config.evaluation.privacy_utility_analysis:
            logger.info("Performing privacy-utility analysis...")
            
            analyzer = PrivacyUtilityAnalyzer(device=device)
            
            # Analyze differential privacy trade-off
            def model_factory():
                return MLP(
                    input_size=config.model.input_size,
                    hidden_sizes=config.model.hidden_sizes,
                    output_size=config.model.output_size,
                    dropout=config.model.dropout,
                    activation=config.model.activation,
                    batch_norm=config.model.batch_norm
                )
            
            # Create training data loader for analysis
            train_dataset = TensorDataset(X_tensor, y_tensor)
            train_loader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True)
            
            # Analyze DP trade-off
            dp_results = analyzer.analyze_differential_privacy_tradeoff(
                model_factory, train_loader, test_loader, criterion
            )
            
            # Generate privacy-utility report
            privacy_utility_report = analyzer.generate_privacy_utility_report()
            logger.info("Privacy-utility analysis completed")
            
            # Add privacy-utility results
            evaluation_results["privacy_utility"] = {
                "differential_privacy": dp_results
            }
        
        # Save results
        logger.info("Saving evaluation results...")
        
        # Save evaluation results
        import json
        results_path = output_dir / "evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2, default=str)
        logger.info(f"Evaluation results saved to {results_path}")
        
        # Save evaluation report
        report_path = output_dir / "evaluation_report.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        logger.info(f"Evaluation report saved to {report_path}")
        
        # Save privacy report if available
        if config.evaluation.membership_inference:
            privacy_report_path = output_dir / "privacy_report.txt"
            with open(privacy_report_path, 'w') as f:
                f.write(privacy_report)
            logger.info(f"Privacy report saved to {privacy_report_path}")
        
        # Save privacy-utility report if available
        if config.evaluation.privacy_utility_analysis:
            privacy_utility_report_path = output_dir / "privacy_utility_report.txt"
            with open(privacy_utility_report_path, 'w') as f:
                f.write(privacy_utility_report)
            logger.info(f"Privacy-utility report saved to {privacy_utility_report_path}")
        
        # Create visualizations
        if config.output.save_plots:
            logger.info("Creating visualizations...")
            
            from viz.plots import PrivacyVisualizer
            
            visualizer = PrivacyVisualizer()
            
            # Create plots directory
            plots_dir = output_dir / "plots"
            plots_dir.mkdir(exist_ok=True)
            
            # Plot privacy-utility curve if available
            if "privacy_utility" in evaluation_results:
                dp_results = evaluation_results["privacy_utility"]["differential_privacy"]
                visualizer.plot_privacy_utility_curve(
                    dp_results["epsilon_values"],
                    dp_results["accuracy_values"],
                    dp_results.get("loss_values"),
                    save_path=str(plots_dir / "privacy_utility_curve.png"),
                    show_plot=False
                )
            
            # Plot membership inference results if available
            if "privacy" in evaluation_results and "membership_inference" in evaluation_results["privacy"]:
                mi_results = evaluation_results["privacy"]["membership_inference"]
                visualizer.plot_membership_inference_results(
                    mi_results,
                    save_path=str(plots_dir / "membership_inference.png"),
                    show_plot=False
                )
            
            # Create interactive dashboard
            visualizer.create_interactive_privacy_dashboard(
                evaluation_results,
                save_path=str(plots_dir / "interactive_dashboard.html")
            )
            
            logger.info(f"Visualizations saved to {plots_dir}")
        
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
