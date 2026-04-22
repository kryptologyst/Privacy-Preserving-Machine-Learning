"""Data utilities for privacy-preserving ML."""

import hashlib
import re
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd


def hash_pii(data: Union[str, int, float], salt: Optional[str] = None) -> str:
    """Hash personally identifiable information (PII) for anonymization.
    
    Args:
        data: PII data to hash.
        salt: Optional salt for additional security.
        
    Returns:
        str: Hashed value.
    """
    if data is None:
        return ""
    
    # Convert to string and normalize
    data_str = str(data).lower().strip()
    
    # Add salt if provided
    if salt:
        data_str = f"{data_str}{salt}"
    
    # Hash using SHA-256
    return hashlib.sha256(data_str.encode()).hexdigest()[:16]


def anonymize_data(
    df: pd.DataFrame,
    pii_columns: List[str],
    salt: Optional[str] = None,
    preserve_format: bool = True,
) -> pd.DataFrame:
    """Anonymize PII columns in a DataFrame.
    
    Args:
        df: Input DataFrame.
        pii_columns: List of column names containing PII.
        salt: Optional salt for hashing.
        preserve_format: Whether to preserve the original format (e.g., email structure).
        
    Returns:
        pd.DataFrame: DataFrame with anonymized PII columns.
    """
    df_anon = df.copy()
    
    for col in pii_columns:
        if col in df_anon.columns:
            if preserve_format:
                # Preserve format for common PII types
                if "email" in col.lower():
                    df_anon[col] = df_anon[col].apply(
                        lambda x: anonymize_email(x, salt) if pd.notna(x) else x
                    )
                elif "phone" in col.lower():
                    df_anon[col] = df_anon[col].apply(
                        lambda x: anonymize_phone(x, salt) if pd.notna(x) else x
                    )
                elif "ip" in col.lower():
                    df_anon[col] = df_anon[col].apply(
                        lambda x: anonymize_ip(x, salt) if pd.notna(x) else x
                    )
                else:
                    df_anon[col] = df_anon[col].apply(
                        lambda x: hash_pii(x, salt) if pd.notna(x) else x
                    )
            else:
                df_anon[col] = df_anon[col].apply(
                    lambda x: hash_pii(x, salt) if pd.notna(x) else x
                )
    
    return df_anon


def anonymize_email(email: str, salt: Optional[str] = None) -> str:
    """Anonymize email address while preserving format.
    
    Args:
        email: Email address to anonymize.
        salt: Optional salt for hashing.
        
    Returns:
        str: Anonymized email address.
    """
    if pd.isna(email) or not email:
        return email
    
    # Split email into local and domain parts
    if "@" in email:
        local, domain = email.split("@", 1)
        # Hash local part, keep domain structure
        hashed_local = hash_pii(local, salt)
        return f"{hashed_local}@{domain}"
    else:
        return hash_pii(email, salt)


def anonymize_phone(phone: str, salt: Optional[str] = None) -> str:
    """Anonymize phone number while preserving format.
    
    Args:
        phone: Phone number to anonymize.
        salt: Optional salt for hashing.
        
    Returns:
        str: Anonymized phone number.
    """
    if pd.isna(phone) or not phone:
        return phone
    
    # Remove non-digit characters
    digits = re.sub(r"\D", "", phone)
    
    if len(digits) >= 4:
        # Keep last 4 digits, hash the rest
        prefix = digits[:-4]
        suffix = digits[-4:]
        hashed_prefix = hash_pii(prefix, salt)[:len(prefix)]
        return f"{hashed_prefix}{suffix}"
    else:
        return hash_pii(phone, salt)


def anonymize_ip(ip: str, salt: Optional[str] = None) -> str:
    """Anonymize IP address while preserving format.
    
    Args:
        ip: IP address to anonymize.
        salt: Optional salt for hashing.
        
    Returns:
        str: Anonymized IP address.
    """
    if pd.isna(ip) or not ip:
        return ip
    
    # Handle IPv4
    if "." in ip:
        parts = ip.split(".")
        if len(parts) == 4:
            # Keep first two octets, hash the rest
            hashed_parts = [hash_pii(part, salt)[:3] for part in parts[2:]]
            return f"{parts[0]}.{parts[1]}.{'.'.join(hashed_parts)}"
    
    # Handle IPv6 or other formats
    return hash_pii(ip, salt)


def detect_pii_columns(df: pd.DataFrame) -> List[str]:
    """Detect potential PII columns in a DataFrame.
    
    Args:
        df: Input DataFrame.
        
    Returns:
        List[str]: List of column names that likely contain PII.
    """
    pii_patterns = {
        "email": r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
        "phone": r"^[\+]?[1-9][\d]{0,15}$",
        "ip": r"^(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$",
        "ssn": r"^\d{3}-?\d{2}-?\d{4}$",
        "credit_card": r"^\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}$",
    }
    
    pii_columns = []
    
    for col in df.columns:
        col_lower = col.lower()
        
        # Check column name patterns
        if any(keyword in col_lower for keyword in ["email", "phone", "ip", "ssn", "credit"]):
            pii_columns.append(col)
            continue
        
        # Check data patterns for string columns
        if df[col].dtype == "object":
            sample_values = df[col].dropna().head(100)
            if len(sample_values) > 0:
                for pattern_name, pattern in pii_patterns.items():
                    matches = sample_values.astype(str).str.match(pattern, na=False)
                    if matches.sum() > len(sample_values) * 0.5:  # 50% match threshold
                        pii_columns.append(col)
                        break
    
    return pii_columns


def add_noise_to_data(
    data: np.ndarray,
    noise_scale: float = 0.1,
    noise_type: str = "gaussian",
    seed: Optional[int] = None,
) -> np.ndarray:
    """Add noise to data for privacy protection.
    
    Args:
        data: Input data array.
        noise_scale: Scale of the noise to add.
        noise_type: Type of noise ("gaussian", "laplace").
        seed: Random seed for reproducibility.
        
    Returns:
        np.ndarray: Data with added noise.
    """
    if seed is not None:
        np.random.seed(seed)
    
    if noise_type == "gaussian":
        noise = np.random.normal(0, noise_scale, data.shape)
    elif noise_type == "laplace":
        noise = np.random.laplace(0, noise_scale, data.shape)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")
    
    return data + noise


def calculate_privacy_risk_score(
    data: np.ndarray,
    sensitivity: float = 1.0,
    epsilon: float = 1.0,
) -> float:
    """Calculate a privacy risk score for the data.
    
    Args:
        data: Input data array.
        sensitivity: Sensitivity of the data.
        epsilon: Privacy parameter.
        
    Returns:
        float: Privacy risk score (higher = more risk).
    """
    # Simple privacy risk metric based on data variance and privacy parameters
    data_variance = np.var(data)
    risk_score = (data_variance * sensitivity) / epsilon
    
    return float(risk_score)
