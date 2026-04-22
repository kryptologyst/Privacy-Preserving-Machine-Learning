"""Privacy and utility metrics for model evaluation."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
from torch.utils.data import DataLoader

from ..utils.device import get_device
from ..utils.logging import PrivacyLogger

logger = logging.getLogger(__name__)


class PrivacyMetrics:
    """Privacy-specific metrics for model evaluation."""
    
    def __init__(self, device: Optional[torch.device] = None):
        """Initialize privacy metrics.
        
        Args:
            device: Device to use for computation.
        """
        self.device = device or get_device()
        self.privacy_logger = PrivacyLogger()
    
    def calculate_differential_privacy_metrics(
        self,
        epsilon: float,
        delta: float,
        noise_multiplier: float,
        max_grad_norm: float,
        n_samples: int,
        n_epochs: int,
    ) -> Dict[str, float]:
        """Calculate differential privacy metrics.
        
        Args:
            epsilon: Privacy parameter epsilon.
            delta: Privacy parameter delta.
            noise_multiplier: Noise multiplier used.
            max_grad_norm: Maximum gradient norm.
            n_samples: Number of training samples.
            n_epochs: Number of training epochs.
            
        Returns:
            Dictionary with DP metrics.
        """
        # Privacy budget utilization
        privacy_budget_utilization = min(1.0, epsilon / 10.0)  # Assuming max epsilon of 10
        
        # Privacy-utility trade-off score
        privacy_utility_score = self._calculate_privacy_utility_score(
            epsilon, delta, noise_multiplier
        )
        
        # Privacy risk score
        privacy_risk_score = self._calculate_privacy_risk_score(
            epsilon, delta, noise_multiplier, n_samples
        )
        
        metrics = {
            "epsilon": epsilon,
            "delta": delta,
            "noise_multiplier": noise_multiplier,
            "max_grad_norm": max_grad_norm,
            "privacy_budget_utilization": privacy_budget_utilization,
            "privacy_utility_score": privacy_utility_score,
            "privacy_risk_score": privacy_risk_score,
            "n_samples": n_samples,
            "n_epochs": n_epochs,
        }
        
        self.privacy_logger.log_evaluation("differential_privacy", epsilon, privacy_impact=True)
        
        return metrics
    
    def _calculate_privacy_utility_score(
        self,
        epsilon: float,
        delta: float,
        noise_multiplier: float,
    ) -> float:
        """Calculate privacy-utility trade-off score.
        
        Args:
            epsilon: Privacy parameter epsilon.
            delta: Privacy parameter delta.
            noise_multiplier: Noise multiplier.
            
        Returns:
            Privacy-utility score (0-1, higher is better).
        """
        # Lower epsilon and delta are better for privacy
        # Higher noise multiplier indicates more privacy protection
        privacy_score = 1.0 / (1.0 + epsilon) * (1.0 / (1.0 + delta)) * noise_multiplier
        
        # Normalize to 0-1 range
        return min(1.0, privacy_score / 10.0)
    
    def _calculate_privacy_risk_score(
        self,
        epsilon: float,
        delta: float,
        noise_multiplier: float,
        n_samples: int,
    ) -> float:
        """Calculate privacy risk score.
        
        Args:
            epsilon: Privacy parameter epsilon.
            delta: Privacy parameter delta.
            noise_multiplier: Noise multiplier.
            n_samples: Number of training samples.
            
        Returns:
            Privacy risk score (0-1, higher is more risky).
        """
        # Higher epsilon and delta increase risk
        # Lower noise multiplier increases risk
        # More samples can increase risk (more information)
        risk_score = (epsilon * delta * n_samples) / (noise_multiplier + 1e-8)
        
        # Normalize to 0-1 range
        return min(1.0, risk_score / 1000.0)
    
    def calculate_membership_inference_risk(
        self,
        attack_accuracy: float,
        attack_auc: float,
        attack_precision: float,
        attack_recall: float,
    ) -> Dict[str, float]:
        """Calculate membership inference attack risk metrics.
        
        Args:
            attack_accuracy: Attack model accuracy.
            attack_auc: Attack model AUC.
            attack_precision: Attack model precision.
            attack_recall: Attack model recall.
            
        Returns:
            Dictionary with membership inference risk metrics.
        """
        # Overall risk score
        risk_score = (attack_accuracy + attack_auc + attack_precision + attack_recall) / 4.0
        
        # Risk level classification
        if risk_score < 0.6:
            risk_level = "low"
        elif risk_score < 0.8:
            risk_level = "medium"
        else:
            risk_level = "high"
        
        metrics = {
            "attack_accuracy": attack_accuracy,
            "attack_auc": attack_auc,
            "attack_precision": attack_precision,
            "attack_recall": attack_recall,
            "risk_score": risk_score,
            "risk_level": risk_level,
        }
        
        self.privacy_logger.log_evaluation("membership_inference_risk", risk_score, privacy_impact=True)
        
        return metrics
    
    def calculate_federated_learning_metrics(
        self,
        n_clients: int,
        client_fraction: float,
        communication_rounds: int,
        model_size_mb: float,
        privacy_budget: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Calculate federated learning privacy metrics.
        
        Args:
            n_clients: Number of clients.
            client_fraction: Fraction of clients participating.
            communication_rounds: Number of communication rounds.
            model_size_mb: Model size in MB.
            privacy_budget: Optional privacy budget information.
            
        Returns:
            Dictionary with federated learning metrics.
        """
        # Communication overhead
        n_participating = int(n_clients * client_fraction)
        total_communication = communication_rounds * n_participating * model_size_mb * 2  # upload + download
        
        # Privacy benefits
        data_isolation_score = 1.0  # Data never leaves clients
        aggregation_privacy = 1.0 / (1.0 + communication_rounds)  # More rounds = less privacy
        
        # Overall privacy score
        privacy_score = (data_isolation_score + aggregation_privacy) / 2.0
        
        metrics = {
            "n_clients": n_clients,
            "client_fraction": client_fraction,
            "n_participating": n_participating,
            "communication_rounds": communication_rounds,
            "model_size_mb": model_size_mb,
            "total_communication_mb": total_communication,
            "data_isolation_score": data_isolation_score,
            "aggregation_privacy": aggregation_privacy,
            "privacy_score": privacy_score,
        }
        
        if privacy_budget:
            metrics.update(privacy_budget)
        
        self.privacy_logger.log_evaluation("federated_learning_privacy", privacy_score, privacy_impact=True)
        
        return metrics


class ModelEvaluator:
    """Comprehensive model evaluator for privacy-preserving ML."""
    
    def __init__(self, device: Optional[torch.device] = None):
        """Initialize model evaluator.
        
        Args:
            device: Device to use for computation.
        """
        self.device = device or get_device()
        self.privacy_metrics = PrivacyMetrics(device)
        self.privacy_logger = PrivacyLogger()
    
    def evaluate_model(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        criterion: nn.Module,
        privacy_info: Optional[Dict] = None,
    ) -> Dict[str, Union[float, Dict]]:
        """Comprehensive model evaluation.
        
        Args:
            model: Model to evaluate.
            test_loader: Test data loader.
            criterion: Loss function.
            privacy_info: Optional privacy information.
            
        Returns:
            Dictionary with evaluation results.
        """
        # Standard model evaluation
        model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                loss = criterion(output, target)
                
                total_loss += loss.item()
                
                if output.dim() > 1:
                    # Classification case
                    probabilities = torch.softmax(output, dim=1)
                    predictions = torch.argmax(output, dim=1)
                    all_probabilities.extend(probabilities.cpu().numpy())
                else:
                    # Regression case
                    predictions = output.squeeze()
                    all_probabilities.extend(output.cpu().numpy())
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        # Calculate standard metrics
        avg_loss = total_loss / len(test_loader)
        predictions = np.array(all_predictions)
        targets = np.array(all_targets)
        probabilities = np.array(all_probabilities)
        
        # Classification metrics
        if len(probabilities.shape) > 1 and probabilities.shape[1] > 1:
            # Multi-class classification
            accuracy = accuracy_score(targets, predictions)
            precision = precision_score(targets, predictions, average='weighted')
            recall = recall_score(targets, predictions, average='weighted')
            f1 = f1_score(targets, predictions, average='weighted')
            
            # AUC for multi-class
            try:
                auc = roc_auc_score(targets, probabilities, multi_class='ovr', average='weighted')
            except:
                auc = 0.0
            
            # Average precision
            try:
                avg_precision = average_precision_score(targets, probabilities, average='weighted')
            except:
                avg_precision = 0.0
            
            # Confusion matrix
            cm = confusion_matrix(targets, predictions)
            
            classification_metrics = {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "auc": auc,
                "average_precision": avg_precision,
                "confusion_matrix": cm.tolist(),
            }
        else:
            # Binary classification or regression
            if len(np.unique(targets)) == 2:
                # Binary classification
                accuracy = accuracy_score(targets, predictions)
                precision = precision_score(targets, predictions)
                recall = recall_score(targets, predictions)
                f1 = f1_score(targets, predictions)
                
                try:
                    auc = roc_auc_score(targets, probabilities)
                    avg_precision = average_precision_score(targets, probabilities)
                except:
                    auc = 0.0
                    avg_precision = 0.0
                
                cm = confusion_matrix(targets, predictions)
                
                classification_metrics = {
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "auc": auc,
                    "average_precision": avg_precision,
                    "confusion_matrix": cm.tolist(),
                }
            else:
                # Regression
                mse = np.mean((predictions - targets) ** 2)
                mae = np.mean(np.abs(predictions - targets))
                rmse = np.sqrt(mse)
                r2 = 1 - (np.sum((targets - predictions) ** 2) / np.sum((targets - np.mean(targets)) ** 2))
                
                classification_metrics = {
                    "mse": mse,
                    "mae": mae,
                    "rmse": rmse,
                    "r2": r2,
                }
        
        # Combine results
        results = {
            "loss": avg_loss,
            "metrics": classification_metrics,
            "n_samples": len(targets),
        }
        
        # Add privacy metrics if available
        if privacy_info:
            privacy_metrics = self._evaluate_privacy_metrics(privacy_info)
            results["privacy"] = privacy_metrics
        
        # Log evaluation
        self.privacy_logger.log_evaluation("model_evaluation", accuracy if 'accuracy' in classification_metrics else avg_loss)
        
        return results
    
    def _evaluate_privacy_metrics(self, privacy_info: Dict) -> Dict[str, float]:
        """Evaluate privacy-specific metrics.
        
        Args:
            privacy_info: Privacy information dictionary.
            
        Returns:
            Dictionary with privacy metrics.
        """
        privacy_metrics = {}
        
        # Differential privacy metrics
        if "differential_privacy" in privacy_info:
            dp_info = privacy_info["differential_privacy"]
            dp_metrics = self.privacy_metrics.calculate_differential_privacy_metrics(
                epsilon=dp_info.get("epsilon", 0.0),
                delta=dp_info.get("delta", 1e-5),
                noise_multiplier=dp_info.get("noise_multiplier", 0.0),
                max_grad_norm=dp_info.get("max_grad_norm", 1.0),
                n_samples=dp_info.get("n_samples", 0),
                n_epochs=dp_info.get("n_epochs", 0),
            )
            privacy_metrics["differential_privacy"] = dp_metrics
        
        # Membership inference risk
        if "membership_inference" in privacy_info:
            mi_info = privacy_info["membership_inference"]
            mi_metrics = self.privacy_metrics.calculate_membership_inference_risk(
                attack_accuracy=mi_info.get("accuracy", 0.0),
                attack_auc=mi_info.get("auc", 0.0),
                attack_precision=mi_info.get("precision", 0.0),
                attack_recall=mi_info.get("recall", 0.0),
            )
            privacy_metrics["membership_inference"] = mi_metrics
        
        # Federated learning metrics
        if "federated_learning" in privacy_info:
            fl_info = privacy_info["federated_learning"]
            fl_metrics = self.privacy_metrics.calculate_federated_learning_metrics(
                n_clients=fl_info.get("n_clients", 0),
                client_fraction=fl_info.get("client_fraction", 0.0),
                communication_rounds=fl_info.get("communication_rounds", 0),
                model_size_mb=fl_info.get("model_size_mb", 0.0),
                privacy_budget=fl_info.get("privacy_budget"),
            )
            privacy_metrics["federated_learning"] = fl_metrics
        
        return privacy_metrics
    
    def compare_models(
        self,
        models: List[nn.Module],
        test_loader: DataLoader,
        criterion: nn.Module,
        model_names: Optional[List[str]] = None,
        privacy_info_list: Optional[List[Dict]] = None,
    ) -> Dict[str, Dict]:
        """Compare multiple models.
        
        Args:
            models: List of models to compare.
            test_loader: Test data loader.
            criterion: Loss function.
            model_names: Optional names for models.
            privacy_info_list: Optional privacy information for each model.
            
        Returns:
            Dictionary with comparison results.
        """
        if model_names is None:
            model_names = [f"Model_{i}" for i in range(len(models))]
        
        if privacy_info_list is None:
            privacy_info_list = [None] * len(models)
        
        comparison_results = {}
        
        for model, name, privacy_info in zip(models, model_names, privacy_info_list):
            results = self.evaluate_model(model, test_loader, criterion, privacy_info)
            comparison_results[name] = results
        
        return comparison_results
    
    def generate_evaluation_report(
        self,
        evaluation_results: Dict[str, Union[float, Dict]],
        model_name: str = "Model",
    ) -> str:
        """Generate a comprehensive evaluation report.
        
        Args:
            evaluation_results: Results from model evaluation.
            model_name: Name of the model.
            
        Returns:
            Formatted evaluation report.
        """
        report = []
        report.append("=" * 60)
        report.append(f"MODEL EVALUATION REPORT: {model_name}")
        report.append("=" * 60)
        
        # Basic metrics
        report.append("BASIC METRICS:")
        report.append(f"  Loss: {evaluation_results['loss']:.4f}")
        report.append(f"  Samples: {evaluation_results['n_samples']}")
        report.append("")
        
        # Classification/Regression metrics
        metrics = evaluation_results["metrics"]
        report.append("PERFORMANCE METRICS:")
        
        if "accuracy" in metrics:
            report.append(f"  Accuracy: {metrics['accuracy']:.4f}")
            report.append(f"  Precision: {metrics['precision']:.4f}")
            report.append(f"  Recall: {metrics['recall']:.4f}")
            report.append(f"  F1-Score: {metrics['f1']:.4f}")
            if "auc" in metrics:
                report.append(f"  AUC: {metrics['auc']:.4f}")
            if "average_precision" in metrics:
                report.append(f"  Average Precision: {metrics['average_precision']:.4f}")
        else:
            # Regression metrics
            report.append(f"  MSE: {metrics['mse']:.4f}")
            report.append(f"  MAE: {metrics['mae']:.4f}")
            report.append(f"  RMSE: {metrics['rmse']:.4f}")
            report.append(f"  R²: {metrics['r2']:.4f}")
        
        report.append("")
        
        # Privacy metrics
        if "privacy" in evaluation_results:
            privacy_metrics = evaluation_results["privacy"]
            report.append("PRIVACY METRICS:")
            
            if "differential_privacy" in privacy_metrics:
                dp_metrics = privacy_metrics["differential_privacy"]
                report.append("  Differential Privacy:")
                report.append(f"    ε (epsilon): {dp_metrics['epsilon']:.4f}")
                report.append(f"    δ (delta): {dp_metrics['delta']:.2e}")
                report.append(f"    Noise Multiplier: {dp_metrics['noise_multiplier']:.4f}")
                report.append(f"    Privacy Risk Score: {dp_metrics['privacy_risk_score']:.4f}")
            
            if "membership_inference" in privacy_metrics:
                mi_metrics = privacy_metrics["membership_inference"]
                report.append("  Membership Inference Risk:")
                report.append(f"    Attack Accuracy: {mi_metrics['attack_accuracy']:.4f}")
                report.append(f"    Attack AUC: {mi_metrics['attack_auc']:.4f}")
                report.append(f"    Risk Level: {mi_metrics['risk_level'].upper()}")
            
            if "federated_learning" in privacy_metrics:
                fl_metrics = privacy_metrics["federated_learning"]
                report.append("  Federated Learning:")
                report.append(f"    Clients: {fl_metrics['n_clients']}")
                report.append(f"    Privacy Score: {fl_metrics['privacy_score']:.4f}")
                report.append(f"    Communication: {fl_metrics['total_communication_mb']:.2f} MB")
            
            report.append("")
        
        report.append("=" * 60)
        
        return "\n".join(report)
