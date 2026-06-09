import pandas as pd
import numpy as np

def impute_numerical_simple(df: pd.DataFrame, columns: list, strategy: str = 'median') -> pd.DataFrame:
    """
    Imputes missing values in numerical columns using a global strategy (mean or median).
    """
    df_clean = df.copy()
    for col in columns:
        if col not in df_clean.columns:
            continue
        if strategy == 'median':
            fill_value = df_clean[col].median()
        elif strategy == 'mean':
            fill_value = df_clean[col].mean()
        else:
            raise ValueError("Strategy must be either 'mean' or 'median'")
        df_clean[col] = df_clean[col].fillna(fill_value)
    return df_clean

def impute_categorical_simple(df: pd.DataFrame, columns: list, fill_value: str = 'Missing') -> pd.DataFrame:
    """
    Imputes missing values in categorical columns.
    Can either use the mode (most frequent value) or a constant placeholder like 'Missing'.
    """
    df_clean = df.copy()
    for col in columns:
        if col not in df_clean.columns:
            continue
        if fill_value == 'mode':
            val = df_clean[col].mode()[0]
        else:
            val = fill_value
        df_clean[col] = df_clean[col].fillna(val)
    return df_clean

def impute_conditional_group(df: pd.DataFrame, target_col: str, group_col: str, strategy: str = 'median') -> pd.DataFrame:
    """
    Imputes missing values in a target column based on the aggregated value (mean/median) 
    of a grouping column. E.g., fill missing 'Salary' with the median salary of their 'JobTitle'.
    
    This is a high-value technique often asked in coding interviews.
    """
    df_clean = df.copy()
    if target_col not in df_clean.columns or group_col not in df_clean.columns:
        return df_clean
    
    # Calculate group aggregates
    if strategy == 'median':
        group_aggregates = df_clean.groupby(group_col)[target_col].transform('median')
        # Fallback to global median if the entire group is null
        global_fallback = df_clean[target_col].median()
    elif strategy == 'mean':
        group_aggregates = df_clean.groupby(group_col)[target_col].transform('mean')
        # Fallback to global mean if the entire group is null
        global_fallback = df_clean[target_col].mean()
    else:
        raise ValueError("Strategy must be either 'mean' or 'median'")
        
    # Fill missing values using the group aggregate, fallback to global if group aggregate is NaN
    df_clean[target_col] = df_clean[target_col].fillna(group_aggregates).fillna(global_fallback)
    return df_clean
