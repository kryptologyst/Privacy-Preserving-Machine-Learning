"""Privacy-preserving ML visualization utilities."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

from ..utils.logging import PrivacyLogger

logger = logging.getLogger(__name__)


class PrivacyVisualizer:
    """Visualization utilities for privacy-preserving ML."""
    
    def __init__(self, style: str = "seaborn-v0_8"):
        """Initialize privacy visualizer.
        
        Args:
            style: Matplotlib style to use.
        """
        self.style = style
        self.privacy_logger = PrivacyLogger()
        
        # Set up plotting style
        plt.style.use(style)
        sns.set_palette("husl")
        
        # Color schemes for privacy visualizations
        self.colors = {
            "privacy": "#2E86AB",  # Blue
            "utility": "#A23B72",  # Pink
            "tradeoff": "#F18F01",  # Orange
            "risk": "#C73E1D",  # Red
            "baseline": "#6C757D",  # Gray
        }
    
    def plot_privacy_utility_curve(
        self,
        epsilon_values: List[float],
        accuracy_values: List[float],
        loss_values: Optional[List[float]] = None,
        title: str = "Privacy-Utility Trade-off",
        save_path: Optional[str] = None,
        show_plot: bool = True,
    ) -> None:
        """Plot privacy-utility trade-off curve.
        
        Args:
            epsilon_values: List of epsilon values.
            accuracy_values: List of accuracy values.
            loss_values: Optional list of loss values.
            title: Plot title.
            save_path: Optional path to save the plot.
            show_plot: Whether to display the plot.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot accuracy vs epsilon
        ax1.plot(epsilon_values, accuracy_values, 'o-', color=self.colors["utility"], linewidth=2, markersize=6)
        ax1.set_xlabel('Privacy Parameter (ε)', fontsize=12)
        ax1.set_ylabel('Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy vs Privacy', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_xscale('log')
        
        # Add privacy zones
        ax1.axvspan(0, 1, alpha=0.2, color='green', label='Strong Privacy')
        ax1.axvspan(1, 10, alpha=0.2, color='yellow', label='Moderate Privacy')
        ax1.axvspan(10, 100, alpha=0.2, color='red', label='Weak Privacy')
        ax1.legend()
        
        # Plot loss vs epsilon if available
        if loss_values:
            ax2.plot(epsilon_values, loss_values, 's-', color=self.colors["privacy"], linewidth=2, markersize=6)
            ax2.set_xlabel('Privacy Parameter (ε)', fontsize=12)
            ax2.set_ylabel('Loss', fontsize=12)
            ax2.set_title('Loss vs Privacy', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.set_xscale('log')
        else:
            ax2.axis('off')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Privacy-utility curve saved to {save_path}")
        
        if show_plot:
            plt.show()
    
    def plot_membership_inference_results(
        self,
        attack_results: Dict[str, float],
        title: str = "Membership Inference Attack Results",
        save_path: Optional[str] = None,
        show_plot: bool = True,
    ) -> None:
        """Plot membership inference attack results.
        
        Args:
            attack_results: Dictionary with attack results.
            title: Plot title.
            save_path: Optional path to save the plot.
            show_plot: Whether to display the plot.
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        # Extract metrics
        accuracy = attack_results.get("accuracy", 0.0)
        auc = attack_results.get("auc", 0.0)
        precision = attack_results.get("precision", 0.0)
        recall = attack_results.get("recall", 0.0)
        f1 = attack_results.get("f1", 0.0)
        risk_score = attack_results.get("risk_score", 0.0)
        
        # Plot 1: Attack performance metrics
        metrics = ["Accuracy", "AUC", "Precision", "Recall", "F1"]
        values = [accuracy, auc, precision, recall, f1]
        colors = [self.colors["risk"] if v > 0.7 else self.colors["privacy"] for v in values]
        
        bars1 = ax1.bar(metrics, values, color=colors, alpha=0.7)
        ax1.set_ylabel('Score', fontsize=12)
        ax1.set_title('Attack Performance Metrics', fontsize=14, fontweight='bold')
        ax1.set_ylim(0, 1)
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars1, values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Privacy risk score
        risk_levels = ["Low", "Medium", "High"]
        risk_colors = [self.colors["privacy"], self.colors["tradeoff"], self.colors["risk"]]
        
        if risk_score < 0.3:
            risk_idx = 0
        elif risk_score < 0.6:
            risk_idx = 1
        else:
            risk_idx = 2
        
        bars2 = ax2.bar(risk_levels, [0.3, 0.6, 1.0], color=risk_colors, alpha=0.3)
        bars2[risk_idx].set_alpha(0.8)
        ax2.bar(risk_levels[risk_idx], risk_score, color=risk_colors[risk_idx], alpha=0.8)
        ax2.set_ylabel('Risk Score', fontsize=12)
        ax2.set_title('Privacy Risk Assessment', fontsize=14, fontweight='bold')
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3)
        
        # Add risk score label
        ax2.text(risk_idx, risk_score + 0.05, f'{risk_score:.3f}', 
                ha='center', va='bottom', fontweight='bold', fontsize=12)
        
        # Plot 3: ROC curve simulation (simplified)
        fpr = np.linspace(0, 1, 100)
        tpr = auc * fpr + (1 - auc) * fpr  # Simplified ROC curve
        ax3.plot(fpr, tpr, color=self.colors["risk"], linewidth=2, label=f'AUC = {auc:.3f}')
        ax3.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
        ax3.set_xlabel('False Positive Rate', fontsize=12)
        ax3.set_ylabel('True Positive Rate', fontsize=12)
        ax3.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Privacy vs Utility trade-off
        privacy_scores = [1.0 - risk_score]  # Higher privacy = lower risk
        utility_scores = [accuracy]  # Use accuracy as utility proxy
        
        ax4.scatter(privacy_scores, utility_scores, s=200, c=self.colors["tradeoff"], alpha=0.7)
        ax4.set_xlabel('Privacy Score', fontsize=12)
        ax4.set_ylabel('Utility Score', fontsize=12)
        ax4.set_title('Privacy vs Utility', fontsize=14, fontweight='bold')
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.grid(True, alpha=0.3)
        
        # Add quadrant labels
        ax4.text(0.25, 0.75, 'High Privacy\nLow Utility', ha='center', va='center', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.5))
        ax4.text(0.75, 0.75, 'High Privacy\nHigh Utility', ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.5))
        ax4.text(0.25, 0.25, 'Low Privacy\nLow Utility', ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.5))
        ax4.text(0.75, 0.25, 'Low Privacy\nHigh Utility', ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.5))
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Membership inference results saved to {save_path}")
        
        if show_plot:
            plt.show()
    
    def plot_federated_learning_analysis(
        self,
        fl_results: Dict[str, List[float]],
        title: str = "Federated Learning Analysis",
        save_path: Optional[str] = None,
        show_plot: bool = True,
    ) -> None:
        """Plot federated learning analysis results.
        
        Args:
            fl_results: Dictionary with federated learning results.
            title: Plot title.
            save_path: Optional path to save the plot.
            show_plot: Whether to display the plot.
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        client_fractions = fl_results["client_fractions"]
        accuracy_values = fl_results["accuracy_values"]
        loss_values = fl_results["loss_values"]
        privacy_scores = fl_results["privacy_scores"]
        
        # Plot 1: Accuracy vs Client Participation
        ax1.plot(client_fractions, accuracy_values, 'o-', color=self.colors["utility"], 
                linewidth=2, markersize=6)
        ax1.set_xlabel('Client Participation Fraction', fontsize=12)
        ax1.set_ylabel('Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy vs Participation', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 1)
        
        # Plot 2: Loss vs Client Participation
        ax2.plot(client_fractions, loss_values, 's-', color=self.colors["privacy"], 
                linewidth=2, markersize=6)
        ax2.set_xlabel('Client Participation Fraction', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.set_title('Loss vs Participation', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 1)
        
        # Plot 3: Privacy Score vs Client Participation
        ax3.plot(client_fractions, privacy_scores, '^-', color=self.colors["tradeoff"], 
                linewidth=2, markersize=6)
        ax3.set_xlabel('Client Participation Fraction', fontsize=12)
        ax3.set_ylabel('Privacy Score', fontsize=12)
        ax3.set_title('Privacy vs Participation', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        
        # Plot 4: Privacy-Utility Trade-off
        ax4.scatter(privacy_scores, accuracy_values, s=100, c=client_fractions, 
                   cmap='viridis', alpha=0.7)
        ax4.set_xlabel('Privacy Score', fontsize=12)
        ax4.set_ylabel('Accuracy (%)', fontsize=12)
        ax4.set_title('Privacy-Utility Trade-off', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(ax4.collections[0], ax=ax4)
        cbar.set_label('Client Participation', fontsize=12)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Federated learning analysis saved to {save_path}")
        
        if show_plot:
            plt.show()
    
    def create_interactive_privacy_dashboard(
        self,
        analysis_results: Dict[str, Dict],
        save_path: Optional[str] = None,
    ) -> None:
        """Create an interactive privacy dashboard using Plotly.
        
        Args:
            analysis_results: Dictionary with analysis results.
            save_path: Optional path to save the dashboard.
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Privacy-Utility Trade-off', 'Membership Inference Risk',
                          'Federated Learning Analysis', 'Noise Impact Analysis'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Plot 1: Privacy-Utility Trade-off (if available)
        if "differential_privacy" in analysis_results:
            dp_results = analysis_results["differential_privacy"]
            fig.add_trace(
                go.Scatter(
                    x=dp_results["epsilon_values"],
                    y=dp_results["accuracy_values"],
                    mode='lines+markers',
                    name='Accuracy',
                    line=dict(color=self.colors["utility"], width=3),
                    marker=dict(size=8)
                ),
                row=1, col=1
            )
        
        # Plot 2: Membership Inference Risk (if available)
        if "membership_inference" in analysis_results:
            mi_results = analysis_results["membership_inference"]
            metrics = ["Accuracy", "AUC", "Precision", "Recall", "F1"]
            values = [mi_results.get("accuracy", 0), mi_results.get("auc", 0),
                     mi_results.get("precision", 0), mi_results.get("recall", 0),
                     mi_results.get("f1", 0)]
            
            fig.add_trace(
                go.Bar(
                    x=metrics,
                    y=values,
                    name='Attack Metrics',
                    marker_color=[self.colors["risk"] if v > 0.7 else self.colors["privacy"] for v in values]
                ),
                row=1, col=2
            )
        
        # Plot 3: Federated Learning Analysis (if available)
        if "federated_learning" in analysis_results:
            fl_results = analysis_results["federated_learning"]
            fig.add_trace(
                go.Scatter(
                    x=fl_results["client_fractions"],
                    y=fl_results["accuracy_values"],
                    mode='lines+markers',
                    name='FL Accuracy',
                    line=dict(color=self.colors["utility"], width=3),
                    marker=dict(size=8)
                ),
                row=2, col=1
            )
        
        # Plot 4: Noise Impact Analysis (if available)
        if "noise_impact" in analysis_results:
            noise_results = analysis_results["noise_impact"]
            fig.add_trace(
                go.Scatter(
                    x=noise_results["noise_levels"],
                    y=noise_results["accuracy_values"],
                    mode='lines+markers',
                    name='Noise Impact',
                    line=dict(color=self.colors["tradeoff"], width=3),
                    marker=dict(size=8)
                ),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Privacy-Preserving ML Dashboard",
            title_x=0.5,
            title_font_size=20,
            showlegend=False,
            height=800,
            template="plotly_white"
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Privacy Parameter (ε)", row=1, col=1)
        fig.update_yaxes(title_text="Accuracy (%)", row=1, col=1)
        
        fig.update_xaxes(title_text="Attack Metrics", row=1, col=2)
        fig.update_yaxes(title_text="Score", row=1, col=2)
        
        fig.update_xaxes(title_text="Client Participation", row=2, col=1)
        fig.update_yaxes(title_text="Accuracy (%)", row=2, col=1)
        
        fig.update_xaxes(title_text="Noise Level", row=2, col=2)
        fig.update_yaxes(title_text="Accuracy (%)", row=2, col=2)
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Interactive dashboard saved to {save_path}")
        
        fig.show()
    
    def plot_model_comparison(
        self,
        comparison_results: Dict[str, Dict],
        metric: str = "accuracy",
        title: str = "Model Comparison",
        save_path: Optional[str] = None,
        show_plot: bool = True,
    ) -> None:
        """Plot model comparison results.
        
        Args:
            comparison_results: Dictionary with model comparison results.
            metric: Metric to compare.
            title: Plot title.
            save_path: Optional path to save the plot.
            show_plot: Whether to display the plot.
        """
        model_names = list(comparison_results.keys())
        metric_values = []
        
        for model_name in model_names:
            if "metrics" in comparison_results[model_name]:
                metrics = comparison_results[model_name]["metrics"]
                if metric in metrics:
                    metric_values.append(metrics[metric])
                else:
                    metric_values.append(0.0)
            else:
                metric_values.append(0.0)
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(model_names, metric_values, color=self.colors["utility"], alpha=0.7)
        ax.set_ylabel(f'{metric.capitalize()}', fontsize=12)
        ax.set_title(f'{title} - {metric.capitalize()} Comparison', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Rotate x-axis labels if needed
        if len(model_names) > 5:
            plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison saved to {save_path}")
        
        if show_plot:
            plt.show()
    
    def save_all_plots(
        self,
        analysis_results: Dict[str, Dict],
        output_dir: str = "assets/plots",
    ) -> None:
        """Save all plots to a directory.
        
        Args:
            analysis_results: Dictionary with analysis results.
            output_dir: Output directory for plots.
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save privacy-utility curve
        if "differential_privacy" in analysis_results:
            dp_results = analysis_results["differential_privacy"]
            self.plot_privacy_utility_curve(
                dp_results["epsilon_values"],
                dp_results["accuracy_values"],
                dp_results.get("loss_values"),
                save_path=f"{output_dir}/privacy_utility_curve.png",
                show_plot=False
            )
        
        # Save membership inference results
        if "membership_inference" in analysis_results:
            mi_results = analysis_results["membership_inference"]
            self.plot_membership_inference_results(
                mi_results,
                save_path=f"{output_dir}/membership_inference.png",
                show_plot=False
            )
        
        # Save federated learning analysis
        if "federated_learning" in analysis_results:
            fl_results = analysis_results["federated_learning"]
            self.plot_federated_learning_analysis(
                fl_results,
                save_path=f"{output_dir}/federated_learning.png",
                show_plot=False
            )
        
        # Save interactive dashboard
        self.create_interactive_privacy_dashboard(
            analysis_results,
            save_path=f"{output_dir}/interactive_dashboard.html"
        )
        
        logger.info(f"All plots saved to {output_dir}")
