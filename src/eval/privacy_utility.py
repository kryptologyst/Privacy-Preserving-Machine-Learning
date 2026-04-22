"""Privacy-utility trade-off analysis for machine learning models."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.device import get_device
from ..utils.logging import PrivacyLogger

logger = logging.getLogger(__name__)


class PrivacyUtilityAnalyzer:
    """Analyzer for privacy-utility trade-offs in machine learning."""
    
    def __init__(self, device: Optional[torch.device] = None):
        """Initialize privacy-utility analyzer.
        
        Args:
            device: Device to use for computation.
        """
        self.device = device or get_device()
        self.privacy_logger = PrivacyLogger()
        
        # Analysis results
        self.analysis_results = {}
    
    def analyze_differential_privacy_tradeoff(
        self,
        model_factory,
        train_loader: DataLoader,
        test_loader: DataLoader,
        criterion: nn.Module,
        noise_multipliers: List[float] = [0.1, 0.5, 1.0, 2.0, 5.0],
        max_grad_norm: float = 1.0,
        epochs: int = 10,
    ) -> Dict[str, List[float]]:
        """Analyze privacy-utility trade-off for differential privacy.
        
        Args:
            model_factory: Function that creates a new model instance.
            train_loader: Training data loader.
            test_loader: Test data loader.
            criterion: Loss function.
            noise_multipliers: List of noise multipliers to test.
            max_grad_norm: Maximum gradient norm for clipping.
            epochs: Number of training epochs.
            
        Returns:
            Dictionary with privacy-utility analysis results.
        """
        logger.info("Starting differential privacy trade-off analysis")
        
        epsilon_values = []
        accuracy_values = []
        loss_values = []
        
        for noise_mult in noise_multipliers:
            logger.info(f"Testing noise multiplier: {noise_mult}")
            
            # Create new model
            model = model_factory().to(self.device)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            
            # Train with differential privacy
            from ..models.differential_privacy import DPTrainer
            
            dp_trainer = DPTrainer(
                model=model,
                optimizer=optimizer,
                data_loader=train_loader,
                noise_multiplier=noise_mult,
                max_grad_norm=max_grad_norm,
            )
            
            # Train model
            for epoch in range(epochs):
                metrics = dp_trainer.train_epoch(criterion, epoch, verbose=False)
                
                # Stop if privacy budget exceeded
                if dp_trainer.is_privacy_budget_exceeded():
                    logger.warning(f"Privacy budget exceeded at epoch {epoch}")
                    break
            
            # Evaluate model
            model.eval()
            test_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = model(data)
                    test_loss += criterion(output, target).item()
                    
                    if output.dim() > 1:
                        pred = output.argmax(dim=1)
                        correct += pred.eq(target).sum().item()
                        total += target.size(0)
            
            # Calculate metrics
            avg_loss = test_loss / len(test_loader)
            accuracy = 100.0 * correct / total if total > 0 else 0.0
            
            # Get privacy budget
            privacy_budget = dp_trainer.get_privacy_budget()
            epsilon = privacy_budget["epsilon"]
            
            epsilon_values.append(epsilon)
            accuracy_values.append(accuracy)
            loss_values.append(avg_loss)
            
            logger.info(f"Noise {noise_mult}: ε={epsilon:.4f}, Accuracy={accuracy:.2f}%, Loss={avg_loss:.4f}")
        
        results = {
            "noise_multipliers": noise_multipliers,
            "epsilon_values": epsilon_values,
            "accuracy_values": accuracy_values,
            "loss_values": loss_values,
        }
        
        self.analysis_results["differential_privacy"] = results
        
        # Log analysis completion
        self.privacy_logger.log_evaluation("privacy_utility_analysis", np.mean(accuracy_values))
        
        return results
    
    def analyze_federated_learning_tradeoff(
        self,
        model_factory,
        client_data_loaders: List[DataLoader],
        test_loader: DataLoader,
        criterion: nn.Module,
        client_fractions: List[float] = [0.1, 0.3, 0.5, 0.7, 1.0],
        local_epochs: int = 1,
        communication_rounds: int = 10,
    ) -> Dict[str, List[float]]:
        """Analyze privacy-utility trade-off for federated learning.
        
        Args:
            model_factory: Function that creates a new model instance.
            client_data_loaders: List of data loaders for each client.
            test_loader: Test data loader.
            criterion: Loss function.
            client_fractions: List of client participation fractions to test.
            local_epochs: Number of local training epochs.
            communication_rounds: Number of communication rounds.
            
        Returns:
            Dictionary with federated learning analysis results.
        """
        logger.info("Starting federated learning trade-off analysis")
        
        participation_values = []
        accuracy_values = []
        loss_values = []
        privacy_scores = []
        
        for client_fraction in client_fractions:
            logger.info(f"Testing client fraction: {client_fraction}")
            
            # Create global model
            global_model = model_factory().to(self.device)
            
            # Set up federated trainer
            from ..models.federated_learning import FederatedTrainer
            
            federated_trainer = FederatedTrainer(
                global_model=global_model,
                n_clients=len(client_data_loaders),
                client_fraction=client_fraction,
                local_epochs=local_epochs,
                aggregation_method="fedavg",
            )
            
            # Set up clients
            federated_trainer.setup_clients(client_data_loaders, learning_rate=0.01)
            
            # Train federated model
            for round_num in range(communication_rounds):
                metrics = federated_trainer.train_round(round_num, criterion, verbose=False)
            
            # Evaluate global model
            global_model.eval()
            test_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = global_model(data)
                    test_loss += criterion(output, target).item()
                    
                    if output.dim() > 1:
                        pred = output.argmax(dim=1)
                        correct += pred.eq(target).sum().item()
                        total += target.size(0)
            
            # Calculate metrics
            avg_loss = test_loss / len(test_loader)
            accuracy = 100.0 * correct / total if total > 0 else 0.0
            
            # Calculate privacy score (higher participation = lower privacy)
            privacy_score = 1.0 - client_fraction
            
            participation_values.append(client_fraction)
            accuracy_values.append(accuracy)
            loss_values.append(avg_loss)
            privacy_scores.append(privacy_score)
            
            logger.info(f"Client fraction {client_fraction}: Accuracy={accuracy:.2f}%, Loss={avg_loss:.4f}, Privacy={privacy_score:.4f}")
        
        results = {
            "client_fractions": client_fractions,
            "participation_values": participation_values,
            "accuracy_values": accuracy_values,
            "loss_values": loss_values,
            "privacy_scores": privacy_scores,
        }
        
        self.analysis_results["federated_learning"] = results
        
        # Log analysis completion
        self.privacy_logger.log_evaluation("federated_learning_analysis", np.mean(accuracy_values))
        
        return results
    
    def analyze_noise_impact(
        self,
        model_factory,
        train_loader: DataLoader,
        test_loader: DataLoader,
        criterion: nn.Module,
        noise_levels: List[float] = [0.0, 0.1, 0.2, 0.5, 1.0],
        epochs: int = 10,
    ) -> Dict[str, List[float]]:
        """Analyze the impact of data noise on model performance.
        
        Args:
            model_factory: Function that creates a new model instance.
            train_loader: Training data loader.
            test_loader: Test data loader.
            criterion: Loss function.
            noise_levels: List of noise levels to test.
            epochs: Number of training epochs.
            
        Returns:
            Dictionary with noise impact analysis results.
        """
        logger.info("Starting noise impact analysis")
        
        noise_values = []
        accuracy_values = []
        loss_values = []
        
        for noise_level in noise_levels:
            logger.info(f"Testing noise level: {noise_level}")
            
            # Create new model
            model = model_factory().to(self.device)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            
            # Train model with noisy data
            model.train()
            for epoch in range(epochs):
                epoch_loss = 0.0
                for data, target in train_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    
                    # Add noise to data
                    if noise_level > 0:
                        noise = torch.normal(0, noise_level, size=data.shape, device=data.device)
                        data = data + noise
                    
                    optimizer.zero_grad()
                    output = model(data)
                    loss = criterion(output, target)
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                
                if epoch % 5 == 0:
                    logger.info(f"Epoch {epoch}, Loss: {epoch_loss/len(train_loader):.4f}")
            
            # Evaluate model
            model.eval()
            test_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = model(data)
                    test_loss += criterion(output, target).item()
                    
                    if output.dim() > 1:
                        pred = output.argmax(dim=1)
                        correct += pred.eq(target).sum().item()
                        total += target.size(0)
            
            # Calculate metrics
            avg_loss = test_loss / len(test_loader)
            accuracy = 100.0 * correct / total if total > 0 else 0.0
            
            noise_values.append(noise_level)
            accuracy_values.append(accuracy)
            loss_values.append(avg_loss)
            
            logger.info(f"Noise {noise_level}: Accuracy={accuracy:.2f}%, Loss={avg_loss:.4f}")
        
        results = {
            "noise_levels": noise_levels,
            "accuracy_values": accuracy_values,
            "loss_values": loss_values,
        }
        
        self.analysis_results["noise_impact"] = results
        
        # Log analysis completion
        self.privacy_logger.log_evaluation("noise_impact_analysis", np.mean(accuracy_values))
        
        return results
    
    def plot_privacy_utility_curves(
        self,
        save_path: Optional[str] = None,
        show_plot: bool = True,
    ) -> None:
        """Plot privacy-utility trade-off curves.
        
        Args:
            save_path: Optional path to save the plot.
            show_plot: Whether to display the plot.
        """
        if not self.analysis_results:
            logger.warning("No analysis results available for plotting")
            return
        
        # Create subplots
        n_analyses = len(self.analysis_results)
        fig, axes = plt.subplots(1, n_analyses, figsize=(5 * n_analyses, 4))
        
        if n_analyses == 1:
            axes = [axes]
        
        for i, (analysis_type, results) in enumerate(self.analysis_results.items()):
            ax = axes[i]
            
            if analysis_type == "differential_privacy":
                # Plot epsilon vs accuracy
                ax.plot(results["epsilon_values"], results["accuracy_values"], 'bo-', label='Accuracy')
                ax.set_xlabel('Privacy Parameter (ε)')
                ax.set_ylabel('Accuracy (%)')
                ax.set_title('Differential Privacy Trade-off')
                ax.grid(True, alpha=0.3)
                ax.legend()
                
            elif analysis_type == "federated_learning":
                # Plot participation vs accuracy
                ax.plot(results["participation_values"], results["accuracy_values"], 'ro-', label='Accuracy')
                ax.set_xlabel('Client Participation Fraction')
                ax.set_ylabel('Accuracy (%)')
                ax.set_title('Federated Learning Trade-off')
                ax.grid(True, alpha=0.3)
                ax.legend()
                
            elif analysis_type == "noise_impact":
                # Plot noise level vs accuracy
                ax.plot(results["noise_levels"], results["accuracy_values"], 'go-', label='Accuracy')
                ax.set_xlabel('Noise Level')
                ax.set_ylabel('Accuracy (%)')
                ax.set_title('Noise Impact Analysis')
                ax.grid(True, alpha=0.3)
                ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Privacy-utility curves saved to {save_path}")
        
        if show_plot:
            plt.show()
    
    def calculate_optimal_privacy_parameters(
        self,
        target_accuracy: float = 80.0,
        max_epsilon: float = 10.0,
    ) -> Dict[str, Union[float, str]]:
        """Calculate optimal privacy parameters for a target accuracy.
        
        Args:
            target_accuracy: Target accuracy percentage.
            max_epsilon: Maximum acceptable epsilon value.
            
        Returns:
            Dictionary with optimal parameters.
        """
        if "differential_privacy" not in self.analysis_results:
            logger.warning("Differential privacy analysis not available")
            return {}
        
        results = self.analysis_results["differential_privacy"]
        
        # Find the best noise multiplier that achieves target accuracy
        best_noise_mult = None
        best_epsilon = None
        best_accuracy = 0.0
        
        for i, accuracy in enumerate(results["accuracy_values"]):
            epsilon = results["epsilon_values"][i]
            noise_mult = results["noise_multipliers"][i]
            
            if accuracy >= target_accuracy and epsilon <= max_epsilon:
                if best_noise_mult is None or epsilon < best_epsilon:
                    best_noise_mult = noise_mult
                    best_epsilon = epsilon
                    best_accuracy = accuracy
        
        if best_noise_mult is None:
            return {
                "status": "no_solution",
                "message": f"No configuration found for target accuracy {target_accuracy}% with max epsilon {max_epsilon}",
            }
        
        return {
            "status": "optimal_found",
            "noise_multiplier": best_noise_mult,
            "epsilon": best_epsilon,
            "accuracy": best_accuracy,
            "target_accuracy": target_accuracy,
            "max_epsilon": max_epsilon,
        }
    
    def generate_privacy_utility_report(
        self,
        save_path: Optional[str] = None,
    ) -> str:
        """Generate a comprehensive privacy-utility analysis report.
        
        Args:
            save_path: Optional path to save the report.
            
        Returns:
            Formatted analysis report.
        """
        report = []
        report.append("=" * 60)
        report.append("PRIVACY-UTILITY TRADE-OFF ANALYSIS REPORT")
        report.append("=" * 60)
        
        if not self.analysis_results:
            report.append("No analysis results available.")
            return "\n".join(report)
        
        for analysis_type, results in self.analysis_results.items():
            report.append(f"\n{analysis_type.upper().replace('_', ' ')} ANALYSIS:")
            report.append("-" * 40)
            
            if analysis_type == "differential_privacy":
                report.append("Noise Multiplier | Epsilon | Accuracy | Loss")
                report.append("-" * 50)
                for i in range(len(results["noise_multipliers"])):
                    report.append(
                        f"{results['noise_multipliers'][i]:12.2f} | "
                        f"{results['epsilon_values'][i]:7.4f} | "
                        f"{results['accuracy_values'][i]:8.2f} | "
                        f"{results['loss_values'][i]:6.4f}"
                    )
                
                # Find best trade-off
                best_idx = np.argmax(results["accuracy_values"])
                report.append(f"\nBest Configuration:")
                report.append(f"  Noise Multiplier: {results['noise_multipliers'][best_idx]:.2f}")
                report.append(f"  Epsilon: {results['epsilon_values'][best_idx]:.4f}")
                report.append(f"  Accuracy: {results['accuracy_values'][best_idx]:.2f}%")
                
            elif analysis_type == "federated_learning":
                report.append("Client Fraction | Accuracy | Loss | Privacy Score")
                report.append("-" * 55)
                for i in range(len(results["client_fractions"])):
                    report.append(
                        f"{results['client_fractions'][i]:13.2f} | "
                        f"{results['accuracy_values'][i]:8.2f} | "
                        f"{results['loss_values'][i]:6.4f} | "
                        f"{results['privacy_scores'][i]:12.4f}"
                    )
                
                # Find best trade-off
                best_idx = np.argmax(results["accuracy_values"])
                report.append(f"\nBest Configuration:")
                report.append(f"  Client Fraction: {results['client_fractions'][best_idx]:.2f}")
                report.append(f"  Accuracy: {results['accuracy_values'][best_idx]:.2f}%")
                report.append(f"  Privacy Score: {results['privacy_scores'][best_idx]:.4f}")
                
            elif analysis_type == "noise_impact":
                report.append("Noise Level | Accuracy | Loss")
                report.append("-" * 35)
                for i in range(len(results["noise_levels"])):
                    report.append(
                        f"{results['noise_levels'][i]:10.2f} | "
                        f"{results['accuracy_values'][i]:8.2f} | "
                        f"{results['loss_values'][i]:6.4f}"
                    )
                
                # Find best trade-off
                best_idx = np.argmax(results["accuracy_values"])
                report.append(f"\nBest Configuration:")
                report.append(f"  Noise Level: {results['noise_levels'][best_idx]:.2f}")
                report.append(f"  Accuracy: {results['accuracy_values'][best_idx]:.2f}%")
        
        report.append("\n" + "=" * 60)
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Privacy-utility report saved to {save_path}")
        
        return report_text
