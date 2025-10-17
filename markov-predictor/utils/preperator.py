import pandas as pd 
def prepare_weekly_data_for_attribution(campaign_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare weekly campaign data for attribution weight application.
    No aggregation needed - weekly granularity is optimal for response curves.
    
    Input: Weekly campaign data with columns:
    - Modalities, channel, spend, time, impressions, conversions
    - Optional: clicks, campaign_id, campaign_name
    
    Output: Weekly data with quarter mapping for attribution weight application
    """
    print(f"\n[WEEKLY DATA PREP] Processing {len(campaign_df)} weekly campaign records")
    # Validate required columns
    required_cols = ["Modalities", "channel", "spend", "time", "impressions", "conversions"]
    missing_cols = [col for col in required_cols if col not in campaign_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    print(f"[WEEKLY DATA PREP] All required columns present: {required_cols}")
    
    # Convert time to datetime and create quarter mapping
    df = campaign_df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["week"] = df["time"].dt.to_period("W").astype(str)
    df["quarter"] = df["time"].dt.to_period("Q").astype(str)  # For attribution mapping
    
    # Add derived metrics at weekly level
    df["ctr"] = df["clicks"] / df["impressions"].replace(0, 1) if "clicks" in df.columns else 0
    df["cpc"] = df["spend"] / df["clicks"].replace(0, 1) if "clicks" in df.columns else 0
    df["conversion_rate"] = df["conversions"] / df["clicks"].replace(0, 1) if "clicks" in df.columns else 0
    df["cost_per_conversion"] = df["spend"] / df["conversions"].replace(0, 1)
    
    print(f"[WEEKLY DATA PREP] Output: {len(df)} records from {df['time'].min()} to {df['time'].max()}")
    print(f"[WEEKLY DATA PREP] Campaign types: {sorted(df['Modalities'].unique())}")
    print(f"[WEEKLY DATA PREP] Channels: {sorted(df['channel'].unique())}")
    print(f"[WEEKLY DATA PREP] Total spend: ${df['spend'].sum():,.2f}, Total conversions: {df['conversions'].sum():.2f}")
    return df

def apply_adstock_transformation(spend_series: pd.Series, adstock_rate: float) -> pd.Series:
    """
    Apply adstock transformation with learned parameter.
    """
    adstocked = spend_series.copy()
    for i in range(1, len(adstocked)):
        adstocked.iloc[i] = spend_series.iloc[i] + adstock_rate * adstocked.iloc[i-1]
    return adstocked
