"""Data loading utilities for privacy-preserving ML."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from ..utils.data_utils import anonymize_data, detect_pii_columns


class DataLoader:
    """Data loader for privacy-preserving ML experiments."""
    
    def __init__(
        self,
        data_dir: str = "data",
        anonymize_pii: bool = True,
        pii_salt: Optional[str] = None,
        random_seed: int = 42,
    ):
        """Initialize the data loader.
        
        Args:
            data_dir: Directory containing data files.
            anonymize_pii: Whether to automatically anonymize PII.
            pii_salt: Salt for PII hashing.
            random_seed: Random seed for reproducibility.
        """
        self.data_dir = Path(data_dir)
        self.anonymize_pii = anonymize_pii
        self.pii_salt = pii_salt
        self.random_seed = random_seed
        
        # Create data directory if it doesn't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_synthetic_data(
        self,
        dataset_type: str = "classification",
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Load synthetic data.
        
        Args:
            dataset_type: Type of synthetic dataset ("classification", "regression", 
                         "medical", "financial").
            **kwargs: Additional arguments for data generation.
            
        Returns:
            Tuple of (X, y, metadata_df).
        """
        from .synthetic import SyntheticDataGenerator
        
        generator = SyntheticDataGenerator(random_seed=self.random_seed)
        
        if dataset_type == "classification":
            return generator.generate_classification_data(**kwargs)
        elif dataset_type == "regression":
            return generator.generate_regression_data(**kwargs)
        elif dataset_type == "medical":
            return generator.generate_medical_data(**kwargs)
        elif dataset_type == "financial":
            return generator.generate_financial_data(**kwargs)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    def load_csv_data(
        self,
        file_path: str,
        target_column: Optional[str] = None,
        feature_columns: Optional[List[str]] = None,
        pii_columns: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], pd.DataFrame]:
        """Load data from CSV file.
        
        Args:
            file_path: Path to the CSV file.
            target_column: Name of the target column.
            feature_columns: List of feature column names.
            pii_columns: List of PII column names to anonymize.
            
        Returns:
            Tuple of (X, y, metadata_df).
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Load CSV
        df = pd.read_csv(file_path)
        
        # Detect PII columns if not specified
        if pii_columns is None and self.anonymize_pii:
            pii_columns = detect_pii_columns(df)
        
        # Anonymize PII
        if pii_columns and self.anonymize_pii:
            df = anonymize_data(df, pii_columns, self.pii_salt)
        
        # Separate features and target
        if target_column and target_column in df.columns:
            y = df[target_column].values
            feature_df = df.drop(columns=[target_column])
        else:
            y = None
            feature_df = df
        
        # Select feature columns
        if feature_columns:
            # Check if all specified columns exist
            missing_cols = set(feature_columns) - set(feature_df.columns)
            if missing_cols:
                raise ValueError(f"Missing columns: {missing_cols}")
            X = feature_df[feature_columns].values
        else:
            # Use all numeric columns as features
            numeric_cols = feature_df.select_dtypes(include=[np.number]).columns
            X = feature_df[numeric_cols].values
        
        # Create metadata DataFrame
        metadata = df.copy()
        
        return X, y, metadata
    
    def create_splits(
        self,
        X: np.ndarray,
        y: np.ndarray,
        metadata: pd.DataFrame,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        stratify: bool = True,
        time_column: Optional[str] = None,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
        """Create train/validation/test splits.
        
        Args:
            X: Feature matrix.
            y: Target vector.
            metadata: Metadata DataFrame.
            train_ratio: Ratio of data for training.
            val_ratio: Ratio of data for validation.
            test_ratio: Ratio of data for testing.
            stratify: Whether to stratify splits by target.
            time_column: Column name for time-based splitting.
            
        Returns:
            Dictionary with 'train', 'val', 'test' splits.
        """
        # Validate ratios
        total_ratio = train_ratio + val_ratio + test_ratio
        if not np.isclose(total_ratio, 1.0):
            raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
        
        # Time-based splitting
        if time_column and time_column in metadata.columns:
            # Sort by time
            sorted_indices = metadata[time_column].argsort()
            X_sorted = X[sorted_indices]
            y_sorted = y[sorted_indices]
            metadata_sorted = metadata.iloc[sorted_indices].reset_index(drop=True)
            
            # Calculate split indices
            n_samples = len(X)
            train_end = int(n_samples * train_ratio)
            val_end = int(n_samples * (train_ratio + val_ratio))
            
            # Create splits
            X_train = X_sorted[:train_end]
            y_train = y_sorted[:train_end]
            metadata_train = metadata_sorted[:train_end]
            
            X_val = X_sorted[train_end:val_end]
            y_val = y_sorted[train_end:val_end]
            metadata_val = metadata_sorted[train_end:val_end]
            
            X_test = X_sorted[val_end:]
            y_test = y_sorted[val_end:]
            metadata_test = metadata_sorted[val_end:]
        else:
            # Random splitting
            stratify_param = y if stratify else None
            
            # First split: train vs (val + test)
            X_train, X_temp, y_train, y_temp, metadata_train, metadata_temp = train_test_split(
                X, y, metadata,
                test_size=(val_ratio + test_ratio),
                stratify=stratify_param,
                random_state=self.random_seed,
            )
            
            # Second split: val vs test
            if val_ratio > 0 and test_ratio > 0:
                val_size = val_ratio / (val_ratio + test_ratio)
                stratify_param = y_temp if stratify else None
                
                X_val, X_test, y_val, y_test, metadata_val, metadata_test = train_test_split(
                    X_temp, y_temp, metadata_temp,
                    test_size=(1 - val_size),
                    stratify=stratify_param,
                    random_state=self.random_seed,
                )
            elif val_ratio > 0:
                X_val, y_val, metadata_val = X_temp, y_temp, metadata_temp
                X_test, y_test, metadata_test = np.array([]), np.array([]), pd.DataFrame()
            else:
                X_test, y_test, metadata_test = X_temp, y_temp, metadata_temp
                X_val, y_val, metadata_val = np.array([]), np.array([]), pd.DataFrame()
        
        return {
            "train": (X_train, y_train, metadata_train),
            "val": (X_val, y_val, metadata_val),
            "test": (X_test, y_test, metadata_test),
        }
    
    def create_torch_dataloaders(
        self,
        splits: Dict[str, Tuple[np.ndarray, np.ndarray, pd.DataFrame]],
        batch_size: int = 32,
        shuffle_train: bool = True,
        num_workers: int = 0,
    ) -> Dict[str, DataLoader]:
        """Create PyTorch DataLoaders from splits.
        
        Args:
            splits: Dictionary of data splits.
            batch_size: Batch size for DataLoaders.
            shuffle_train: Whether to shuffle training data.
            num_workers: Number of worker processes.
            
        Returns:
            Dictionary of DataLoaders.
        """
        dataloaders = {}
        
        for split_name, (X, y, metadata) in splits.items():
            if len(X) == 0:
                continue
            
            # Convert to tensors
            X_tensor = torch.from_numpy(X.astype(np.float32))
            y_tensor = torch.from_numpy(y.astype(np.float32))
            
            # Create dataset
            dataset = TensorDataset(X_tensor, y_tensor)
            
            # Create DataLoader
            shuffle = shuffle_train and split_name == "train"
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
            )
            
            dataloaders[split_name] = dataloader
        
        return dataloaders
    
    def save_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        metadata: pd.DataFrame,
        filename: str,
        format: str = "parquet",
    ) -> None:
        """Save data to file.
        
        Args:
            X: Feature matrix.
            y: Target vector.
            metadata: Metadata DataFrame.
            filename: Output filename.
            format: File format ("parquet", "csv", "npz").
        """
        output_path = self.data_dir / filename
        
        if format == "parquet":
            # Combine features and metadata
            df = metadata.copy()
            for i in range(X.shape[1]):
                df[f"feature_{i}"] = X[:, i]
            if y is not None:
                df["target"] = y
            df.to_parquet(output_path.with_suffix(".parquet"))
        
        elif format == "csv":
            # Combine features and metadata
            df = metadata.copy()
            for i in range(X.shape[1]):
                df[f"feature_{i}"] = X[:, i]
            if y is not None:
                df["target"] = y
            df.to_csv(output_path.with_suffix(".csv"), index=False)
        
        elif format == "npz":
            save_dict = {"X": X, "metadata": metadata}
            if y is not None:
                save_dict["y"] = y
            np.savez(output_path.with_suffix(".npz"), **save_dict)
        
        else:
            raise ValueError(f"Unknown format: {format}")
        
        print(f"Data saved to {output_path.with_suffix(f'.{format}')}")
    
    def load_saved_data(
        self,
        filename: str,
        format: str = "parquet",
    ) -> Tuple[np.ndarray, Optional[np.ndarray], pd.DataFrame]:
        """Load previously saved data.
        
        Args:
            filename: Input filename.
            format: File format ("parquet", "csv", "npz").
            
        Returns:
            Tuple of (X, y, metadata_df).
        """
        input_path = self.data_dir / filename
        
        if format == "parquet":
            df = pd.read_parquet(input_path.with_suffix(".parquet"))
            
            # Extract features and target
            feature_cols = [col for col in df.columns if col.startswith("feature_")]
            X = df[feature_cols].values
            
            y = df["target"].values if "target" in df.columns else None
            
            # Remove feature columns from metadata
            metadata = df.drop(columns=feature_cols + (["target"] if "target" in df.columns else []))
        
        elif format == "csv":
            df = pd.read_csv(input_path.with_suffix(".csv"))
            
            # Extract features and target
            feature_cols = [col for col in df.columns if col.startswith("feature_")]
            X = df[feature_cols].values
            
            y = df["target"].values if "target" in df.columns else None
            
            # Remove feature columns from metadata
            metadata = df.drop(columns=feature_cols + (["target"] if "target" in df.columns else []))
        
        elif format == "npz":
            data = np.load(input_path.with_suffix(".npz"))
            X = data["X"]
            y = data.get("y", None)
            metadata = data["metadata"]
        
        else:
            raise ValueError(f"Unknown format: {format}")
        
        return X, y, metadata
