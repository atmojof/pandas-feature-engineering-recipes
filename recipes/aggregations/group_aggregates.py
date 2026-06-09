import pandas as pd
import numpy as np

def create_historical_aggregates(
    df: pd.DataFrame, 
    group_col: str, 
    target_col: str, 
    agg_funcs: list = ['mean', 'sum', 'max']
) -> pd.DataFrame:
    """
    Computes statistical aggregates (mean, sum, max) of a target column grouped by a specific column.
    Merges them back as new columns prefixed with the aggregation function name.
    """
    df_clean = df.copy()
    if group_col not in df_clean.columns or target_col not in df_clean.columns:
        return df_clean
        
    # Calculate group aggregates
    grouped = df_clean.groupby(group_col)[target_col].agg(agg_funcs).reset_index()
    
    # Rename columns to avoid collision
    rename_dict = {func: f"{group_col}_{target_col}_{func}" for func in agg_funcs}
    grouped = grouped.rename(columns=rename_dict)
    
    # Merge back to keep original shape
    return df_clean.merge(grouped, on=group_col, how='left')

def create_cumulative_sums(df: pd.DataFrame, group_col: str, sort_col: str, target_col: str) -> pd.DataFrame:
    """
    Creates a cumulative running sum of a target column per group, sorted chronologically.
    Useful for LTV or user lifetime spending tracks.
    """
    df_clean = df.copy()
    if group_col not in df_clean.columns or sort_col not in df_clean.columns or target_col not in df_clean.columns:
        return df_clean
        
    # Sort chronologically to ensure cumsum is correct
    df_clean = df_clean.sort_values(by=[group_col, sort_col])
    
    # Calculate cumulative sum within group
    df_clean[f"{group_col}_{target_col}_cumsum"] = df_clean.groupby(group_col)[target_col].cumsum()
    return df_clean

def create_lag_features(df: pd.DataFrame, group_col: str, sort_col: str, target_col: str, lag_periods: int = 1) -> pd.DataFrame:
    """
    Creates lag features (shifting values chronologically within a group).
    E.g., comparing user's current purchase amount to their previous transaction amount.
    """
    df_clean = df.copy()
    if group_col not in df_clean.columns or sort_col not in df_clean.columns or target_col not in df_clean.columns:
        return df_clean
        
    # Sort chronologically
    df_clean = df_clean.sort_values(by=[group_col, sort_col])
    
    # Shift values
    col_name = f"{group_col}_{target_col}_lag_{lag_periods}"
    df_clean[col_name] = df_clean.groupby(group_col)[target_col].shift(lag_periods)
    return df_clean
