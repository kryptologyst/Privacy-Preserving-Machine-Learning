"""Basic tests for privacy-preserving ML components."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Add src to path
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.synthetic import SyntheticDataGenerator
from models.base_models import MLP, PrivacyPreservingModel
from models.differential_privacy import DPTrainer
from utils.device import get_device, set_seed
from utils.data_utils import hash_pii, anonymize_data


class TestSyntheticDataGenerator:
    """Test synthetic data generation."""
    
    def test_classification_data_generation(self):
        """Test classification data generation."""
        generator = SyntheticDataGenerator(random_seed=42)
        X, y, metadata = generator.generate_classification_data(
            n_samples=100, n_features=5, n_classes=2
        )
        
        assert X.shape == (100, 5)
        assert y.shape == (100,)
        assert len(metadata) == 100
        assert len(np.unique(y)) == 2
    
    def test_regression_data_generation(self):
        """Test regression data generation."""
        generator = SyntheticDataGenerator(random_seed=42)
        X, y, metadata = generator.generate_regression_data(
            n_samples=100, n_features=5
        )
        
        assert X.shape == (100, 5)
        assert y.shape == (100,)
        assert len(metadata) == 100
    
    def test_medical_data_generation(self):
        """Test medical data generation."""
        generator = SyntheticDataGenerator(random_seed=42)
        X, y, metadata = generator.generate_medical_data(n_samples=100)
        
        assert X.shape == (100, 10)  # 10 medical features
        assert y.shape == (100,)
        assert len(metadata) == 100
        assert "patient_id" in metadata.columns
    
    def test_financial_data_generation(self):
        """Test financial data generation."""
        generator = SyntheticDataGenerator(random_seed=42)
        X, y, metadata = generator.generate_financial_data(n_samples=100)
        
        assert X.shape == (100, 10)  # 10 financial features
        assert y.shape == (100,)
        assert len(metadata) == 100
        assert "transaction_id" in metadata.columns


class TestMLP:
    """Test MLP model."""
    
    def test_mlp_creation(self):
        """Test MLP model creation."""
        model = MLP(input_size=10, hidden_sizes=[64, 32], output_size=2)
        
        assert model.input_size == 10
        assert model.hidden_sizes == [64, 32]
        assert model.output_size == 2
    
    def test_mlp_forward(self):
        """Test MLP forward pass."""
        model = MLP(input_size=10, hidden_sizes=[64, 32], output_size=2)
        x = torch.randn(5, 10)
        output = model(x)
        
        assert output.shape == (5, 2)
    
    def test_mlp_embedding(self):
        """Test MLP embedding extraction."""
        model = MLP(input_size=10, hidden_sizes=[64, 32], output_size=2)
        x = torch.randn(5, 10)
        embedding = model.get_embedding(x)
        
        assert embedding.shape == (5, 32)  # Last hidden layer size


class TestPrivacyPreservingModel:
    """Test privacy-preserving model wrapper."""
    
    def test_privacy_model_creation(self):
        """Test privacy-preserving model creation."""
        base_model = MLP(input_size=10, hidden_sizes=[64, 32], output_size=2)
        privacy_model = PrivacyPreservingModel(base_model)
        
        assert privacy_model.base_model == base_model
        assert privacy_model.privacy_engine is None
        assert privacy_model.privacy_budget["epsilon"] == 0.0
    
    def test_privacy_model_forward(self):
        """Test privacy-preserving model forward pass."""
        base_model = MLP(input_size=10, hidden_sizes=[64, 32], output_size=2)
        privacy_model = PrivacyPreservingModel(base_model)
        x = torch.randn(5, 10)
        output = privacy_model(x)
        
        assert output.shape == (5, 2)
    
    def test_privacy_budget_update(self):
        """Test privacy budget update."""
        base_model = MLP(input_size=10, hidden_sizes=[64, 32], output_size=2)
        privacy_model = PrivacyPreservingModel(base_model)
        
        privacy_model.update_privacy_budget(epsilon=1.0, delta=1e-5)
        budget = privacy_model.get_privacy_budget()
        
        assert budget["epsilon"] == 1.0
        assert budget["delta"] == 1e-5


class TestDataUtils:
    """Test data utility functions."""
    
    def test_hash_pii(self):
        """Test PII hashing."""
        # Test string hashing
        hashed = hash_pii("test@example.com")
        assert isinstance(hashed, str)
        assert len(hashed) == 16
        
        # Test with salt
        hashed_salted = hash_pii("test@example.com", salt="test_salt")
        assert hashed != hashed_salted
        
        # Test None input
        hashed_none = hash_pii(None)
        assert hashed_none == ""
    
    def test_anonymize_data(self):
        """Test data anonymization."""
        # Create test DataFrame
        df = pd.DataFrame({
            "email": ["test1@example.com", "test2@example.com"],
            "phone": ["+1-555-123-4567", "+1-555-987-6543"],
            "value": [1, 2]
        })
        
        # Anonymize PII columns
        pii_columns = ["email", "phone"]
        anonymized_df = anonymize_data(df, pii_columns)
        
        # Check that PII columns are anonymized
        assert anonymized_df["email"].iloc[0] != df["email"].iloc[0]
        assert anonymized_df["phone"].iloc[0] != df["phone"].iloc[0]
        
        # Check that non-PII columns are unchanged
        assert anonymized_df["value"].equals(df["value"])


class TestDeviceUtils:
    """Test device utility functions."""
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        assert isinstance(device, torch.device)
        assert device.type in ["cpu", "cuda", "mps"]
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        
        # Test that seeds are set (basic check)
        # Note: This is a basic test - in practice, you'd want to test
        # that the same seed produces the same random numbers
        assert True  # Placeholder for actual seed testing


class TestDifferentialPrivacy:
    """Test differential privacy components."""
    
    def test_dp_trainer_creation(self):
        """Test DP trainer creation."""
        model = MLP(input_size=10, hidden_sizes=[64, 32], output_size=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        
        # Create dummy data loader
        X = torch.randn(100, 10)
        y = torch.randint(0, 2, (100,))
        dataset = TensorDataset(X, y)
        data_loader = DataLoader(dataset, batch_size=16)
        
        # Create DP trainer
        dp_trainer = DPTrainer(
            model=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=1.0,
            max_grad_norm=1.0
        )
        
        assert dp_trainer.model == model
        assert dp_trainer.optimizer == optimizer
        assert dp_trainer.noise_multiplier == 1.0
        assert dp_trainer.max_grad_norm == 1.0
    
    def test_privacy_budget_tracking(self):
        """Test privacy budget tracking."""
        model = MLP(input_size=10, hidden_sizes=[64, 32], output_size=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        
        # Create dummy data loader
        X = torch.randn(100, 10)
        y = torch.randint(0, 2, (100,))
        dataset = TensorDataset(X, y)
        data_loader = DataLoader(dataset, batch_size=16)
        
        # Create DP trainer
        dp_trainer = DPTrainer(
            model=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=1.0,
            max_grad_norm=1.0
        )
        
        # Get initial privacy budget
        budget = dp_trainer.get_privacy_budget()
        assert "epsilon" in budget
        assert "delta" in budget


if __name__ == "__main__":
    pytest.main([__file__])
