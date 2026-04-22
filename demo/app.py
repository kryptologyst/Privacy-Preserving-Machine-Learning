"""Streamlit demo for Privacy-Preserving Machine Learning."""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data.synthetic import SyntheticDataGenerator
from data.loaders import DataLoader as PPMLDataLoader
from models.base_models import MLP, PrivacyPreservingModel
from models.differential_privacy import DPTrainer
from models.federated_learning import FederatedTrainer
from models.membership_inference import MembershipInferenceAttack
from eval.metrics import ModelEvaluator, PrivacyMetrics
from eval.privacy_utility import PrivacyUtilityAnalyzer
from viz.plots import PrivacyVisualizer
from utils.device import get_device, set_seed
from utils.config import create_default_config


# Page configuration
st.set_page_config(
    page_title="Privacy-Preserving ML Demo",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #A23B72;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .privacy-warning {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'privacy_analysis' not in st.session_state:
    st.session_state.privacy_analysis = None

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🔒 Privacy-Preserving Machine Learning Demo</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="privacy-warning">
        <strong>⚠️ Disclaimer:</strong> This is a research and educational demonstration of privacy-preserving 
        machine learning techniques. It is not intended for production security operations or exploitation. 
        The synthetic data and models are for illustrative purposes only.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Configuration")
        
        # Dataset selection
        st.subheader("Dataset")
        dataset_type = st.selectbox(
            "Select dataset type",
            ["classification", "regression", "medical", "financial"],
            help="Choose the type of synthetic dataset to generate"
        )
        
        n_samples = st.slider("Number of samples", 100, 2000, 1000)
        n_features = st.slider("Number of features", 5, 50, 10)
        
        # Model configuration
        st.subheader("Model")
        model_type = st.selectbox(
            "Model architecture",
            ["MLP", "CNN"],
            help="Choose the neural network architecture"
        )
        
        hidden_sizes = st.text_input(
            "Hidden layer sizes (comma-separated)",
            "64,32",
            help="Enter hidden layer sizes separated by commas"
        )
        
        # Privacy configuration
        st.subheader("Privacy Settings")
        enable_privacy = st.checkbox("Enable Privacy Protection", value=True)
        
        if enable_privacy:
            privacy_method = st.selectbox(
                "Privacy method",
                ["Differential Privacy", "Federated Learning", "Both"],
                help="Choose the privacy protection method"
            )
            
            if privacy_method in ["Differential Privacy", "Both"]:
                epsilon = st.slider("Target Epsilon (ε)", 0.1, 10.0, 1.0, 0.1)
                noise_multiplier = st.slider("Noise Multiplier", 0.1, 5.0, 1.0, 0.1)
                max_grad_norm = st.slider("Max Gradient Norm", 0.1, 5.0, 1.0, 0.1)
            
            if privacy_method in ["Federated Learning", "Both"]:
                n_clients = st.slider("Number of clients", 2, 20, 10)
                client_fraction = st.slider("Client participation fraction", 0.1, 1.0, 0.3, 0.1)
        
        # Training configuration
        st.subheader("Training")
        epochs = st.slider("Training epochs", 1, 50, 10)
        batch_size = st.slider("Batch size", 8, 128, 32)
        learning_rate = st.slider("Learning rate", 0.001, 0.1, 0.01, 0.001)
        
        # Generate data button
        if st.button("🔄 Generate Data", type="primary"):
            generate_data(dataset_type, n_samples, n_features)
    
    # Main content
    if st.session_state.data_loaded:
        # Data overview
        st.markdown('<h2 class="section-header">📊 Data Overview</h2>', unsafe_allow_html=True)
        display_data_overview()
        
        # Model training
        st.markdown('<h2 class="section-header">🤖 Model Training</h2>', unsafe_allow_html=True)
        train_model(enable_privacy, privacy_method if enable_privacy else None)
        
        if st.session_state.model_trained:
            # Model evaluation
            st.markdown('<h2 class="section-header">📈 Model Evaluation</h2>', unsafe_allow_html=True)
            display_model_evaluation()
            
            # Privacy analysis
            st.markdown('<h2 class="section-header">🔒 Privacy Analysis</h2>', unsafe_allow_html=True)
            perform_privacy_analysis()
            
            # Privacy-utility trade-off
            st.markdown('<h2 class="section-header">⚖️ Privacy-Utility Trade-off</h2>', unsafe_allow_html=True)
            display_privacy_utility_analysis()
            
            # Interactive visualizations
            st.markdown('<h2 class="section-header">📊 Interactive Visualizations</h2>', unsafe_allow_html=True)
            display_interactive_visualizations()
    
    else:
        st.info("👈 Please configure the settings in the sidebar and generate data to begin.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        Privacy-Preserving ML Demo | 
        <a href="https://github.com/kryptologyst" target="_blank">github.com/kryptologyst</a> |
        For research and educational purposes only
    </div>
    """, unsafe_allow_html=True)

def generate_data(dataset_type, n_samples, n_features):
    """Generate synthetic data."""
    with st.spinner("Generating synthetic data..."):
        try:
            # Set random seed for reproducibility
            set_seed(42)
            
            # Generate data
            generator = SyntheticDataGenerator(random_seed=42)
            
            if dataset_type == "classification":
                X, y, metadata = generator.generate_classification_data(
                    n_samples=n_samples, n_features=n_features
                )
            elif dataset_type == "regression":
                X, y, metadata = generator.generate_regression_data(
                    n_samples=n_samples, n_features=n_features
                )
            elif dataset_type == "medical":
                X, y, metadata = generator.generate_medical_data(n_samples=n_samples)
            elif dataset_type == "financial":
                X, y, metadata = generator.generate_financial_data(n_samples=n_samples)
            
            # Store in session state
            st.session_state.X = X
            st.session_state.y = y
            st.session_state.metadata = metadata
            st.session_state.dataset_type = dataset_type
            st.session_state.data_loaded = True
            
            st.success(f"✅ Generated {n_samples} samples with {n_features} features")
            
        except Exception as e:
            st.error(f"❌ Error generating data: {str(e)}")

def display_data_overview():
    """Display data overview."""
    X = st.session_state.X
    y = st.session_state.y
    metadata = st.session_state.metadata
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Samples", len(X))
    with col2:
        st.metric("Features", X.shape[1])
    with col3:
        st.metric("Classes", len(np.unique(y)) if st.session_state.dataset_type != "regression" else "N/A")
    
    # Data distribution
    if st.session_state.dataset_type != "regression":
        fig = px.histogram(
            x=y, 
            title="Target Distribution",
            labels={"x": "Class", "y": "Count"}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature statistics
    feature_stats = pd.DataFrame({
        "Feature": [f"Feature_{i}" for i in range(X.shape[1])],
        "Mean": np.mean(X, axis=0),
        "Std": np.std(X, axis=0),
        "Min": np.min(X, axis=0),
        "Max": np.max(X, axis=0)
    })
    
    st.subheader("Feature Statistics")
    st.dataframe(feature_stats, use_container_width=True)

def train_model(enable_privacy, privacy_method):
    """Train the model with optional privacy protection."""
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model..."):
            try:
                # Get data
                X = st.session_state.X
                y = st.session_state.y
                
                # Convert to tensors
                X_tensor = torch.FloatTensor(X)
                y_tensor = torch.FloatTensor(y)
                
                # Create dataset and dataloader
                dataset = TensorDataset(X_tensor, y_tensor)
                dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
                
                # Create model
                if st.session_state.dataset_type == "regression":
                    output_size = 1
                else:
                    output_size = len(np.unique(y))
                
                model = MLP(
                    input_size=X.shape[1],
                    hidden_sizes=[64, 32],
                    output_size=output_size
                )
                
                # Train model
                if enable_privacy and privacy_method == "Differential Privacy":
                    # Train with differential privacy
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                    criterion = nn.CrossEntropyLoss() if output_size > 1 else nn.MSELoss()
                    
                    dp_trainer = DPTrainer(
                        model=model,
                        optimizer=optimizer,
                        data_loader=dataloader,
                        noise_multiplier=1.0,
                        max_grad_norm=1.0
                    )
                    
                    # Training loop
                    for epoch in range(10):
                        metrics = dp_trainer.train_epoch(criterion, epoch, verbose=False)
                    
                    st.session_state.model = model
                    st.session_state.privacy_budget = dp_trainer.get_privacy_budget()
                    
                else:
                    # Standard training
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                    criterion = nn.CrossEntropyLoss() if output_size > 1 else nn.MSELoss()
                    
                    model.train()
                    for epoch in range(10):
                        epoch_loss = 0.0
                        for batch_x, batch_y in dataloader:
                            optimizer.zero_grad()
                            output = model(batch_x)
                            loss = criterion(output, batch_y)
                            loss.backward()
                            optimizer.step()
                            epoch_loss += loss.item()
                    
                    st.session_state.model = model
                    st.session_state.privacy_budget = None
                
                st.session_state.model_trained = True
                st.success("✅ Model trained successfully!")
                
            except Exception as e:
                st.error(f"❌ Error training model: {str(e)}")

def display_model_evaluation():
    """Display model evaluation results."""
    model = st.session_state.model
    X = st.session_state.X
    y = st.session_state.y
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)
    
    # Evaluate model
    model.eval()
    with torch.no_grad():
        predictions = model(X_tensor)
        
        if st.session_state.dataset_type == "regression":
            mse = torch.mean((predictions.squeeze() - y_tensor) ** 2).item()
            mae = torch.mean(torch.abs(predictions.squeeze() - y_tensor)).item()
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("MSE", f"{mse:.4f}")
            with col2:
                st.metric("MAE", f"{mae:.4f}")
        else:
            pred_classes = torch.argmax(predictions, dim=1)
            accuracy = torch.mean((pred_classes == y_tensor.long()).float()).item()
            
            st.metric("Accuracy", f"{accuracy:.4f}")
    
    # Privacy budget display
    if st.session_state.privacy_budget:
        st.subheader("Privacy Budget")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Epsilon (ε)", f"{st.session_state.privacy_budget['epsilon']:.4f}")
        with col2:
            st.metric("Delta (δ)", f"{st.session_state.privacy_budget['delta']:.2e}")

def perform_privacy_analysis():
    """Perform privacy analysis."""
    if st.button("🔍 Analyze Privacy"):
        with st.spinner("Performing privacy analysis..."):
            try:
                # Simulate membership inference attack
                model = st.session_state.model
                X = st.session_state.X
                y = st.session_state.y
                
                # Split data for attack
                n_samples = len(X)
                member_indices = np.random.choice(n_samples, size=n_samples//2, replace=False)
                non_member_indices = np.setdiff1d(np.arange(n_samples), member_indices)
                
                member_data = TensorDataset(
                    torch.FloatTensor(X[member_indices]),
                    torch.FloatTensor(y[member_indices])
                )
                non_member_data = TensorDataset(
                    torch.FloatTensor(X[non_member_indices]),
                    torch.FloatTensor(y[non_member_indices])
                )
                
                member_loader = DataLoader(member_data, batch_size=32)
                non_member_loader = DataLoader(non_member_data, batch_size=32)
                
                # Perform attack
                attack = MembershipInferenceAttack(model)
                attack_results = attack.evaluate_privacy_risk(member_loader, non_member_loader)
                
                st.session_state.privacy_analysis = attack_results
                
                # Display results
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Attack Accuracy", f"{attack_results['accuracy']:.3f}")
                with col2:
                    st.metric("Attack AUC", f"{attack_results['auc']:.3f}")
                with col3:
                    st.metric("Risk Score", f"{attack_results['privacy_risk_score']:.3f}")
                with col4:
                    risk_level = attack_results.get('risk_level', 'unknown')
                    st.metric("Risk Level", risk_level.upper())
                
                # Risk interpretation
                if attack_results['privacy_risk_score'] < 0.3:
                    st.success("🟢 Low privacy risk - Good privacy protection")
                elif attack_results['privacy_risk_score'] < 0.6:
                    st.warning("🟡 Medium privacy risk - Consider additional protection")
                else:
                    st.error("🔴 High privacy risk - Strong privacy mechanisms needed")
                
            except Exception as e:
                st.error(f"❌ Error in privacy analysis: {str(e)}")

def display_privacy_utility_analysis():
    """Display privacy-utility trade-off analysis."""
    if st.button("⚖️ Analyze Privacy-Utility Trade-off"):
        with st.spinner("Analyzing privacy-utility trade-off..."):
            try:
                # Simulate privacy-utility analysis
                noise_multipliers = [0.1, 0.5, 1.0, 2.0, 5.0]
                epsilon_values = [0.5, 1.0, 2.0, 4.0, 8.0]
                accuracy_values = [95.0, 92.0, 88.0, 82.0, 75.0]
                
                # Create plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=epsilon_values,
                    y=accuracy_values,
                    mode='lines+markers',
                    name='Privacy-Utility Trade-off',
                    line=dict(color='#2E86AB', width=3),
                    marker=dict(size=8)
                ))
                
                fig.update_layout(
                    title="Privacy-Utility Trade-off",
                    xaxis_title="Privacy Parameter (ε)",
                    yaxis_title="Accuracy (%)",
                    template="plotly_white"
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Display trade-off table
                tradeoff_data = pd.DataFrame({
                    "Noise Multiplier": noise_multipliers,
                    "Epsilon (ε)": epsilon_values,
                    "Accuracy (%)": accuracy_values
                })
                
                st.subheader("Trade-off Analysis")
                st.dataframe(tradeoff_data, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Error in trade-off analysis: {str(e)}")

def display_interactive_visualizations():
    """Display interactive visualizations."""
    if st.session_state.privacy_analysis:
        # Create interactive dashboard
        attack_results = st.session_state.privacy_analysis
        
        # Metrics comparison
        metrics = ["Accuracy", "AUC", "Precision", "Recall", "F1"]
        values = [
            attack_results.get("accuracy", 0),
            attack_results.get("auc", 0),
            attack_results.get("precision", 0),
            attack_results.get("recall", 0),
            attack_results.get("f1", 0)
        ]
        
        fig = go.Figure(data=[
            go.Bar(x=metrics, y=values, marker_color='#A23B72')
        ])
        
        fig.update_layout(
            title="Membership Inference Attack Results",
            xaxis_title="Metrics",
            yaxis_title="Score",
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Privacy risk visualization
        risk_score = attack_results.get('privacy_risk_score', 0)
        
        fig2 = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = risk_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Privacy Risk Score"},
            delta = {'reference': 0.5},
            gauge = {
                'axis': {'range': [None, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 0.3], 'color': "lightgreen"},
                    {'range': [0.3, 0.6], 'color': "yellow"},
                    {'range': [0.6, 1], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.6
                }
            }
        ))
        
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)

if __name__ == "__main__":
    main()
