"""Synthetic data generation for privacy-preserving ML experiments."""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from typing import Dict, List, Optional, Tuple, Union


class SyntheticDataGenerator:
    """Generate synthetic datasets for privacy-preserving ML experiments."""
    
    def __init__(self, random_seed: int = 42):
        """Initialize the synthetic data generator.
        
        Args:
            random_seed: Random seed for reproducibility.
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
    
    def generate_classification_data(
        self,
        n_samples: int = 1000,
        n_features: int = 10,
        n_classes: int = 2,
        n_informative: Optional[int] = None,
        n_redundant: int = 0,
        n_clusters_per_class: int = 1,
        class_sep: float = 1.0,
        flip_y: float = 0.01,
        noise: float = 0.0,
        add_pii: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Generate synthetic classification data.
        
        Args:
            n_samples: Number of samples to generate.
            n_features: Number of features.
            n_classes: Number of classes.
            n_informative: Number of informative features.
            n_redundant: Number of redundant features.
            n_clusters_per_class: Number of clusters per class.
            class_sep: Class separation.
            flip_y: Fraction of labels to flip.
            noise: Standard deviation of Gaussian noise.
            add_pii: Whether to add synthetic PII columns.
            
        Returns:
            Tuple of (X, y, metadata_df) where metadata_df contains additional info.
        """
        if n_informative is None:
            n_informative = min(n_features, n_classes * 2)
        
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=n_redundant,
            n_classes=n_classes,
            n_clusters_per_class=n_clusters_per_class,
            class_sep=class_sep,
            flip_y=flip_y,
            noise=noise,
            random_state=self.random_seed,
        )
        
        # Create metadata DataFrame
        metadata = self._create_metadata(n_samples, add_pii)
        
        return X, y, metadata
    
    def generate_regression_data(
        self,
        n_samples: int = 1000,
        n_features: int = 10,
        n_informative: Optional[int] = None,
        noise: float = 0.1,
        bias: float = 0.0,
        add_pii: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Generate synthetic regression data.
        
        Args:
            n_samples: Number of samples to generate.
            n_features: Number of features.
            n_informative: Number of informative features.
            noise: Standard deviation of Gaussian noise.
            bias: Bias term.
            add_pii: Whether to add synthetic PII columns.
            
        Returns:
            Tuple of (X, y, metadata_df) where metadata_df contains additional info.
        """
        if n_informative is None:
            n_informative = n_features
        
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            noise=noise,
            bias=bias,
            random_state=self.random_seed,
        )
        
        # Create metadata DataFrame
        metadata = self._create_metadata(n_samples, add_pii)
        
        return X, y, metadata
    
    def generate_medical_data(
        self,
        n_samples: int = 1000,
        add_pii: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Generate synthetic medical data with realistic features.
        
        Args:
            n_samples: Number of samples to generate.
            add_pii: Whether to add synthetic PII columns.
            
        Returns:
            Tuple of (X, y, metadata_df) where metadata_df contains additional info.
        """
        # Medical features: age, blood_pressure, cholesterol, glucose, etc.
        features = [
            "age", "systolic_bp", "diastolic_bp", "cholesterol", "glucose",
            "bmi", "heart_rate", "temperature", "weight", "height"
        ]
        
        n_features = len(features)
        
        # Generate realistic medical data
        X = np.zeros((n_samples, n_features))
        
        # Age (18-80)
        X[:, 0] = np.random.normal(45, 15, n_samples)
        X[:, 0] = np.clip(X[:, 0], 18, 80)
        
        # Blood pressure (correlated with age)
        X[:, 1] = 90 + 0.5 * X[:, 0] + np.random.normal(0, 15, n_samples)  # systolic
        X[:, 2] = 60 + 0.3 * X[:, 0] + np.random.normal(0, 10, n_samples)  # diastolic
        
        # Cholesterol (correlated with age and weight)
        X[:, 3] = 150 + 0.8 * X[:, 0] + np.random.normal(0, 30, n_samples)
        
        # Glucose
        X[:, 4] = np.random.normal(100, 20, n_samples)
        
        # BMI (will be used to generate weight/height)
        X[:, 5] = np.random.normal(25, 5, n_samples)
        
        # Heart rate
        X[:, 6] = np.random.normal(72, 12, n_samples)
        
        # Temperature
        X[:, 7] = np.random.normal(98.6, 0.5, n_samples)
        
        # Weight and height (derived from BMI)
        X[:, 8] = np.random.normal(70, 15, n_samples)  # weight in kg
        X[:, 9] = np.sqrt(X[:, 8] / X[:, 5]) * 100  # height in cm
        
        # Generate binary labels (disease risk)
        risk_score = (
            0.01 * X[:, 0] +  # age
            0.005 * X[:, 1] +  # systolic bp
            0.003 * X[:, 3] +  # cholesterol
            0.002 * X[:, 4] +  # glucose
            np.random.normal(0, 0.1, n_samples)
        )
        y = (risk_score > np.percentile(risk_score, 70)).astype(int)
        
        # Create metadata with medical context
        metadata = self._create_medical_metadata(n_samples, features, add_pii)
        
        return X, y, metadata
    
    def generate_financial_data(
        self,
        n_samples: int = 1000,
        add_pii: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Generate synthetic financial transaction data.
        
        Args:
            n_samples: Number of samples to generate.
            add_pii: Whether to add synthetic PII columns.
            
        Returns:
            Tuple of (X, y, metadata_df) where metadata_df contains additional info.
        """
        # Financial features
        features = [
            "amount", "hour", "day_of_week", "merchant_category", "distance_from_home",
            "previous_amount", "account_balance", "credit_limit", "transaction_count_24h",
            "avg_transaction_amount"
        ]
        
        n_features = len(features)
        X = np.zeros((n_samples, n_features))
        
        # Transaction amount (log-normal distribution)
        X[:, 0] = np.random.lognormal(3, 1.5, n_samples)
        
        # Hour of day (0-23)
        X[:, 1] = np.random.choice(24, n_samples, p=self._get_hour_probabilities())
        
        # Day of week (0-6)
        X[:, 2] = np.random.choice(7, n_samples)
        
        # Merchant category (0-9)
        X[:, 3] = np.random.choice(10, n_samples)
        
        # Distance from home (km)
        X[:, 4] = np.random.exponential(10, n_samples)
        
        # Previous transaction amount
        X[:, 5] = np.random.lognormal(2.5, 1.2, n_samples)
        
        # Account balance
        X[:, 6] = np.random.lognormal(8, 1, n_samples)
        
        # Credit limit
        X[:, 7] = X[:, 6] * np.random.uniform(1.2, 2.0, n_samples)
        
        # Transaction count in last 24h
        X[:, 8] = np.random.poisson(3, n_samples)
        
        # Average transaction amount
        X[:, 9] = np.random.lognormal(2.8, 1.0, n_samples)
        
        # Generate fraud labels based on suspicious patterns
        fraud_score = (
            0.1 * (X[:, 0] > np.percentile(X[:, 0], 95)) +  # high amount
            0.2 * (X[:, 1] < 6) +  # unusual hour
            0.1 * (X[:, 4] > 100) +  # far from home
            0.3 * (X[:, 8] > 10) +  # many transactions
            0.1 * (X[:, 0] > X[:, 9] * 5) +  # much higher than average
            np.random.normal(0, 0.1, n_samples)
        )
        y = (fraud_score > 0.3).astype(int)
        
        # Create metadata with financial context
        metadata = self._create_financial_metadata(n_samples, features, add_pii)
        
        return X, y, metadata
    
    def _create_metadata(self, n_samples: int, add_pii: bool) -> pd.DataFrame:
        """Create metadata DataFrame with optional PII.
        
        Args:
            n_samples: Number of samples.
            add_pii: Whether to add synthetic PII columns.
            
        Returns:
            pd.DataFrame: Metadata DataFrame.
        """
        metadata = pd.DataFrame({
            "sample_id": range(n_samples),
            "timestamp": pd.date_range("2023-01-01", periods=n_samples, freq="1H"),
        })
        
        if add_pii:
            # Add synthetic PII
            metadata["email"] = [
                f"user{i}@example.com" for i in range(n_samples)
            ]
            metadata["phone"] = [
                f"+1-555-{np.random.randint(100, 999)}-{np.random.randint(1000, 9999)}"
                for _ in range(n_samples)
            ]
            metadata["ip_address"] = [
                f"192.168.{np.random.randint(1, 255)}.{np.random.randint(1, 255)}"
                for _ in range(n_samples)
            ]
        
        return metadata
    
    def _create_medical_metadata(
        self, 
        n_samples: int, 
        features: List[str], 
        add_pii: bool
    ) -> pd.DataFrame:
        """Create medical-specific metadata.
        
        Args:
            n_samples: Number of samples.
            features: List of feature names.
            add_pii: Whether to add synthetic PII columns.
            
        Returns:
            pd.DataFrame: Medical metadata DataFrame.
        """
        metadata = self._create_metadata(n_samples, add_pii)
        
        # Add medical-specific fields
        metadata["patient_id"] = [f"P{str(i).zfill(6)}" for i in range(n_samples)]
        metadata["department"] = np.random.choice(
            ["Cardiology", "Neurology", "Oncology", "Emergency", "General"], 
            n_samples
        )
        metadata["insurance_type"] = np.random.choice(
            ["Private", "Medicare", "Medicaid", "Uninsured"], 
            n_samples
        )
        
        return metadata
    
    def _create_financial_metadata(
        self, 
        n_samples: int, 
        features: List[str], 
        add_pii: bool
    ) -> pd.DataFrame:
        """Create financial-specific metadata.
        
        Args:
            n_samples: Number of samples.
            features: List of feature names.
            add_pii: Whether to add synthetic PII columns.
            
        Returns:
            pd.DataFrame: Financial metadata DataFrame.
        """
        metadata = self._create_metadata(n_samples, add_pii)
        
        # Add financial-specific fields
        metadata["transaction_id"] = [f"TXN{str(i).zfill(8)}" for i in range(n_samples)]
        metadata["merchant_name"] = [
            f"Merchant_{np.random.randint(1, 1000)}" for _ in range(n_samples)
        ]
        metadata["card_type"] = np.random.choice(
            ["Visa", "MasterCard", "Amex", "Discover"], 
            n_samples
        )
        metadata["country"] = np.random.choice(
            ["US", "CA", "UK", "DE", "FR", "JP"], 
            n_samples
        )
        
        return metadata
    
    def _get_hour_probabilities(self) -> np.ndarray:
        """Get realistic hour-of-day probabilities for transactions.
        
        Returns:
            np.ndarray: Probability distribution for hours 0-23.
        """
        # Higher probability during business hours, lower at night
        base_probs = np.array([
            0.01, 0.01, 0.01, 0.01, 0.01, 0.02,  # 0-5 AM
            0.03, 0.05, 0.08, 0.10, 0.12, 0.10,  # 6-11 AM
            0.08, 0.06, 0.05, 0.06, 0.08, 0.10,  # 12-5 PM
            0.08, 0.06, 0.04, 0.03, 0.02, 0.01,  # 6-11 PM
        ])
        return base_probs / base_probs.sum()
