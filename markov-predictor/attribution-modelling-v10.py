import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.optimize import minimize, differential_evolution
from utils.whaf_if_analyzer import compare_scenarios, run_whatif_scenario
import dotenv 
import streamlit as st 
import os 
import pickle
import time
import json 
import hashlib

# Optional: Gemini SDK (guarded import)
try:
    import google.generativeai as genai  # pip install google-generativeai
except Exception:
    genai = None
import re

dotenv.load_dotenv()
# print("Current api key: ", os.getenv("GEMINI_API_KEY"))

INPUT_CSV = os.path.join(os.path.dirname(__file__), "data", "ai_studio_code.csv")  
ATTRIBUTION_GROUP_FIELDS = ["Modalities", "quarter"]
ML_GROUP_FIELDS = ["Modalities", "channel"]

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "llm")


def _sanitize_question_filename(question: str) -> str:
    base = question.strip().lower()
    base = re.sub(r"\s+", "-", base)
    base = re.sub(r"[^a-z0-9\-]", "", base)
    base = base.strip("-")
    if not base:
        digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
        base = f"question-{digest}"
    return base


def _get_cache_file_path(question: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    filename = _sanitize_question_filename(question)
    return os.path.join(CACHE_DIR, f"{filename}-{st.session_state.current_budget}.txt")


def read_cached_response(question: str) -> Optional[str]:
    cache_path = _get_cache_file_path(question)
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as cache_file:
            return cache_file.read()
    return None


def write_cached_response(question: str, response: str) -> None:
    cache_path = _get_cache_file_path(question)
    with open(cache_path, "w", encoding="utf-8") as cache_file:
        cache_file.write(response)

def add_quarter_b2b(df: pd.DataFrame, lookback_days: int = 90) -> pd.DataFrame:
    print(f"\n[QUARTER ASSIGNMENT] Processing {len(df)} touchpoints with {lookback_days}-day lookback")
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    
    quarter_series = pd.Series(index=df.index, dtype=object)
    print(f"[QUARTER ASSIGNMENT] Found {df['cookie'].nunique()} unique users, {df['Modalities'].nunique()} campaign types")
    
    for _, g in df.groupby(["Modalities", "cookie"]):
        if (g["conversion"] == 1).any():
            conversion_date = g.loc[g["conversion"] == 1, "time"].min()
            conversion_quarter = conversion_date.to_period("Q")
            cutoff_date = conversion_date - pd.Timedelta(days=lookback_days)
            valid_touches = g[g["time"] >= cutoff_date]
            
            # Assign quarter to valid touches
            quarter_series.loc[valid_touches.index] = str(conversion_quarter)
            # Explicitly set None for excluded touches
            excluded_touches = g[g["time"] < cutoff_date]
            quarter_series.loc[excluded_touches.index] = None
        else:
            # Non-converting: apply same lookback window from last touch
            last_touch_date = g["time"].max()
            last_quarter = last_touch_date.to_period("Q")
            cutoff_date = last_touch_date - pd.Timedelta(days=lookback_days)
            valid_touches = g[g["time"] >= cutoff_date]
            
            # Assign quarter to valid touches within lookback
            quarter_series.loc[valid_touches.index] = str(last_quarter)
            # Explicitly set None for excluded touches
            excluded_touches = g[g["time"] < cutoff_date]
            quarter_series.loc[excluded_touches.index] = None
    
    df["quarter"] = quarter_series
    result_df = df.dropna(subset=["quarter"])
    print(f"[QUARTER ASSIGNMENT] Kept {len(result_df)}/{len(df)} touchpoints after lookback filtering")
    print(f"[QUARTER ASSIGNMENT] Quarters assigned: {sorted(result_df['quarter'].unique())}")
    return result_df

@dataclass
class MarkovGroupResult:
    base_conversion_prob: float
    removal_effects: Dict[str, float]
    weights: Dict[str, float]

def build_paths(df: pd.DataFrame, group_fields: List[str]) -> Dict[Tuple, List[List[str]]]:
    """
    Build ordered channel paths per group (e.g. per Modalities × quarter).
    """
    print(f"\n[PATH BUILDING] Building paths grouped by {group_fields}")
    print(f"[PATH BUILDING] Input data: {len(df)} touchpoints, {df['cookie'].nunique()} users")
    paths_by_group = defaultdict(list)
    df = df.sort_values(group_fields + ["cookie", "time"])

    for keys, g in df.groupby(group_fields + ["cookie"], dropna=True):
        group_key = keys[:-1]  # remove cookie
        ordered = g.sort_values("time") # the groupby may not preserve the sorting order, and hence it is best to sort again since Markov model will be affected otherwise. 
        path = ["START"]
        path.extend(ordered["channel"].astype(str).tolist())
        if (ordered["conversion"] == 1).any():
            path.append("CONVERSION")
        else:
            path.append("NULL")
        paths_by_group[group_key].append(path)

    print(f"[PATH BUILDING] Created {len(paths_by_group)} groups with {sum(len(paths) for paths in paths_by_group.values())} total paths")
    
    # === DEBUGGING START ===
    print(f"\n=== BUILD_PATHS VALIDATION ===")
    print(f"Total groups created: {len(paths_by_group)}")
    print(f"Total paths across all groups: {sum(len(paths) for paths in paths_by_group.values())}")
    
    # Inspect each group
    for group_key, paths in paths_by_group.items():
        print(f"\n--- GROUP: {group_key} ---")
        print(f"Number of paths: {len(paths)}")
        
        # Count conversions vs non-conversions
        conversions = sum(1 for path in paths if path[-1] == 'CONVERSION')
        non_conversions = sum(1 for path in paths if path[-1] == 'NULL')
        print(f"Conversions: {conversions}, Non-conversions: {non_conversions}")
        
        # Show sample paths
        print("Sample paths:")
        for i, path in enumerate(paths[:5]):  # Show first 5 paths
            path_type = "CONVERTING" if path[-1] == 'CONVERSION' else "NON-CONVERTING"
            print(f"  Path {i+1} ({path_type}): {' → '.join(path)}")
        
        # Validation checks for this group
        print("Validation checks:")
        all_start_with_start = all(path[0] == 'START' for path in paths)
        all_end_properly = all(path[-1] in ['CONVERSION', 'NULL'] for path in paths)
        print(f"  ✓ All paths start with START: {all_start_with_start}")
        print(f"  ✓ All paths end with CONVERSION/NULL: {all_end_properly}")
        
        # Check for unique channels in this group
        all_channels = set()
        for path in paths:
            all_channels.update(channel for channel in path if channel not in ['START', 'CONVERSION', 'NULL'])
        print(f"  ✓ Unique channels in group: {sorted(all_channels)}")
    # === DEBUGGING END ===
    
    return paths_by_group

def transition_probs(paths):
    counts = {}
    #  ['START', 'Social', 'CONVERSION']: {['START', 'Social', 'Search', 'CONVERSION']: 0}
    for p in paths:
        for i in range(len(p) - 1):
            a, b = p[i], p[i + 1]
            counts.setdefault(a, {}).setdefault(b, 0)
            counts[a][b] += 1
    
    probs = {a: {b: c / sum(counts[a].values()) for b, c in counts[a].items()} for a in counts}
    return probs

def conversion_probability_from_start(probs: Dict[str, Dict[str, float]]) -> float:
    states = set(probs.keys())
    for d in probs.values():
        states.update(d.keys())
    states.update({"START", "CONVERSION", "NULL"})
    states = sorted(states)

    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    A = np.zeros((n, n))
    b = np.zeros(n)

    # boundary
    A[idx["CONVERSION"], idx["CONVERSION"]] = 1.0
    b[idx["CONVERSION"]] = 1.0
    A[idx["NULL"], idx["NULL"]] = 1.0
    b[idx["NULL"]] = 0.0

    for s in states:
        if s in ("CONVERSION", "NULL"):
            continue
        A[idx[s], idx[s]] = 1.0
        for t, p in probs.get(s, {}).items():
            A[idx[s], idx[t]] -= p

    x = np.linalg.solve(A, b)
    return float(x[idx["START"]])

def remove_channel_from_paths(paths: List[List[str]], channel_to_remove: str) -> List[List[str]]:
    """
    Improved Logic: When a channel is removed, the path terminates just before it.
    This simulates the idea that the user's journey would have ended there.
    """
    new_paths = []
    for p in paths:
        # If the channel to remove is not in the path, keep the path as is.
        if channel_to_remove not in p:
            new_paths.append(p)
            continue

        try:
            removal_index = p.index(channel_to_remove)
            new_path = p[:removal_index]
            
            if len(new_path) == 1 and new_path[0] == "START":
                 # If we only have ['START'], it's a non-converting path.
                 new_path.append("NULL")
            elif new_path[-1] not in ("CONVERSION", "NULL"):
                 new_path.append("NULL")

            new_paths.append(new_path)

        except ValueError:
            new_paths.append(p)
            
    return new_paths

def compute_markov_effects(paths_by_group: Dict[Tuple, List[List[str]]]) -> Dict[Tuple, MarkovGroupResult]:
    results = {}
    # === DEBUGGING START: Focus on one group first ===
    # group_to_debug = list(paths_by_group.keys())[26] # Pick the first group to analyze
    # paths = paths_by_group[group_to_debug]
    # group_key = group_to_debug
    # === Use these variables instead of the loop for focused debugging ===
    # === DEBUGGING END ===
    
    for group_key, paths in paths_by_group.items():
        print(f"\n--- DEBUGGING MARKOV LOGIC FOR GROUP: {group_key} ---")
        base_probs = transition_probs(paths) # all the paths per campaign type - quarter group are sent at a time to this function 
        base_conv = conversion_probability_from_start(base_probs)

        print("Base conv: ", base_conv)

        channels = set(s for p in paths for s in p if s not in ("START", "CONVERSION", "NULL"))

        removal_effects = {}
        for ch in channels:
            pruned_paths = remove_channel_from_paths(paths, ch)
            pruned_probs = transition_probs(pruned_paths)
            pruned_conv = conversion_probability_from_start(pruned_probs)
            # This is the most important print statement!
            print(f"    - Removing '{ch}':")
            print(f"      Pruned Conversion Probability: {pruned_conv:.6f}")
            print(f"      Change (Base - Pruned): {base_conv - pruned_conv:.6f}")
            drop = max(0.0, base_conv - pruned_conv)
            print("Pruned conversions: ", pruned_conv)
            removal_effects[ch] = drop
        total_drop = sum(removal_effects.values())
        print(f"  Total Removal Effect (Sum of Drops): {total_drop:.6f}") 

        weights = {ch: eff / total_drop for ch, eff in removal_effects.items()} if total_drop > 0 else {}
        results[group_key] = MarkovGroupResult(base_conv, removal_effects, weights)
    return results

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
    # df["ctr"] = df["clicks"] / df["impressions"].replace(0, 1) if "clicks" in df.columns else 0
    # df["cpc"] = df["spend"] / df["clicks"].replace(0, 1) if "clicks" in df.columns else 0
    # df["conversion_rate"] = df["conversions"] / df["clicks"].replace(0, 1) if "clicks" in df.columns else 0
    # df["cost_per_conversion"] = df["spend"] / df["conversions"].replace(0, 1)
    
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

def apply_saturation_curve(spend_series: pd.Series, alpha: float, gamma: float) -> pd.Series:
    """
    Apply Hill saturation transformation with learned parameters.
    """
    return (spend_series ** alpha) / (gamma ** alpha + spend_series ** alpha)

def estimate_adstock_saturation_parameters(spend_series: pd.Series, conversions_series: pd.Series):  # should this be done per campaign type-channel combo?
    """
    INDUSTRY STANDARD: Fit adstock and saturation parameters by minimizing 
    prediction error on the spend → conversion relationship.
    
    This directly optimizes the media transformation to best predict conversions.
    """
    print(f"[PARAMETER ESTIMATION] Estimating adstock/saturation parameters for {len(spend_series)} data points")
    print(f"[PARAMETER ESTIMATION] Spend range: ${spend_series.min():.2f} - ${spend_series.max():.2f}, Mean: ${spend_series.mean():.2f}")
    print(f"[PARAMETER ESTIMATION] Conversion range: {conversions_series.min():.2f} - {conversions_series.max():.2f}")
    from sklearn.metrics import mean_squared_error
    import numpy as np
    
    def media_response_function(spend, adstock_rate, alpha, gamma):
        """Complete media response function: spend → adstocked → saturated → conversions"""
        # Apply adstock transformation
        adstocked = apply_adstock_transformation(spend, adstock_rate)
        # Apply saturation transformation  
        saturated = apply_saturation_curve(adstocked, alpha, gamma)
        return saturated
    
    def objective_function(params):
        adstock_rate, alpha, gamma, beta = params
        
        try:
            # Apply media transformations
            transformed_spend = media_response_function(spend_series, adstock_rate, alpha, gamma)
            # print("transformed spend with saturation(adstocked) is :",transformed_spend)
            # Linear response: conversions = beta * transformed_spend
            predicted_conversions = beta * transformed_spend
            
            # Minimize mean squared error
            mse = mean_squared_error(conversions_series, predicted_conversions)
            return mse
            
        except:
            return 1e6  # Return large error if transformation fails
    
    # Parameter bounds: [adstock_rate, alpha, gamma, beta]
    # Scale gamma bounds to create realistic saturation curve (not too flat, not too steep)
    spend_range = spend_series.max() - spend_series.min()
    min_gamma = spend_series.mean() * 0.8  # At least 80% of mean spend
    max_gamma = spend_series.max() * 3.0   # Up to 3x the max spend for balanced saturation
    
    bounds = [
        (0, 0.9),           # adstock_rate: 0-90% carryover
        (0.3, 2.5),         # alpha: saturation curve steepness (lower for gentler curves)
        (min_gamma, max_gamma),  # gamma: saturation inflection point (scaled to spend)
        (0, conversions_series.max() * 2) # beta: response coefficient, allow wider range
    ]
    initial_guess = [0.3, 2.0, spend_series.max() * 1.5, 1.0]  # Use 1.5x max spend as gamma initial guess
    
    print(f"[PARAMETER ESTIMATION] Gamma bounds: ${min_gamma:.2f} - ${max_gamma:.2f}")
    print(f"[PARAMETER ESTIMATION] Initial guess: {initial_guess}")
    
    result = differential_evolution(objective_function, bounds, seed=42)
    
    if result.success:
        # Calculate R² for model performance
        adstock_rate, alpha, gamma, beta = result.x
        transformed_spend = media_response_function(spend_series, adstock_rate, alpha, gamma)
        predicted_conversions = beta * transformed_spend
        
        ss_res = np.sum((conversions_series - predicted_conversions) ** 2)
        ss_tot = np.sum((conversions_series - np.mean(conversions_series)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        print(f"[PARAMETER ESTIMATION] Optimization successful: adstock={adstock_rate:.3f}, alpha={alpha:.3f}, gamma={gamma:.0f}, R²={r_squared:.3f}")
        print(f"[PARAMETER ESTIMATION] Transformed spend range: {transformed_spend.min():.3f} - {transformed_spend.max():.3f}")
        
        return {
            'adstock_rate': adstock_rate,
            'alpha': alpha,
            'gamma': gamma,
            'beta': beta,
            'r_squared': r_squared,
            'mse': result.fun
        }
    else:
        # Fallback to defaults if optimization fails
        print(f"[PARAMETER ESTIMATION] Optimization failed: {result.message}, using defaults")
        return {
            'adstock_rate': 0.3,
            'alpha': 2.0,
            'gamma': 0.5,
            'beta': 1.0,
            'r_squared': 0.0,
            'mse': 1e6
        }

def prepare_response_curve_data_production(attributed_data: pd.DataFrame) -> pd.DataFrame:
    """
    PRODUCTION VERSION: Prepare attributed weekly data with learned parameters.
    
    This estimates optimal adstock/saturation parameters per combo using optimization.
    """
    print(f"\n[FEATURE ENGINEERING] Processing {len(attributed_data)} attributed records")
    print(f"[FEATURE ENGINEERING] Date range: {attributed_data['time'].min()} to {attributed_data['time'].max()}")
    df = attributed_data.copy()
    
    # Store learned parameters for each combo
    learned_parameters = {}
    response_data = []
    combos = df.groupby(['Modalities', 'channel']).size()
    print(f"[FEATURE ENGINEERING] Found {len(combos)} campaign-channel combinations: {dict(combos)}")
    
    for (Modalities, channel), group in df.groupby(['Modalities', 'channel']):
        group = group.sort_values('time').copy()
        
        # Enhanced validation: Check data quality
        if len(group) < 5:
            print(f"⚠️  {Modalities}-{channel}: Only {len(group)} data points, using defaults")
            params = {
                'adstock_rate': 0.3, 'alpha': 2.0, 'gamma': 0.5, 'beta': 1.0,
                'r_squared': 0.0, 'mse': 1e6, 'data_quality': 'insufficient'
            }
        elif group['spend'].sum() == 0:
            print(f"⚠️  {Modalities}-{channel}: Zero spend, using defaults")
            params = {
                'adstock_rate': 0.3, 'alpha': 2.0, 'gamma': 0.5, 'beta': 1.0,
                'r_squared': 0.0, 'mse': 1e6, 'data_quality': 'zero_spend'
            }
        else:
            # Estimate parameters using optimization - PER COMBO
            params = estimate_adstock_saturation_parameters(group['spend'], group['clicks'])
            params['data_quality'] = 'good'
            print(f"✅ {Modalities}-{channel}: adstock={params['adstock_rate']:.3f}, "
                  f"alpha={params['alpha']:.3f}, gamma={params['gamma']:.3f}, "
                  f"R²={params['r_squared']:.3f}")
        
        # Apply transformations with LEARNED parameters (not defaults)
        group['adstocked_spend'] = apply_adstock_transformation(group['spend'], params['adstock_rate'])
        group['saturated_spend'] = apply_saturation_curve(group['adstocked_spend'], params['alpha'], params['gamma'])
        
        # Store parameters for prediction phase
        learned_parameters[(Modalities, channel)] = params  # check this - is this a nested list?
        response_data.append(group)
    
    result_df = pd.concat(response_data, ignore_index=True)
    
    print(f"[FEATURE ENGINEERING] Output: {len(result_df)} records with engineered features")
    print(f"[FEATURE ENGINEERING] Learned parameters for {len(learned_parameters)} combinations")
    print(f"[FEATURE ENGINEERING] Feature columns: {[col for col in result_df.columns if 'spend' in col]}")
    
    # Return both data and learned parameters
    return result_df, learned_parameters

def generate_all_response_curves(
    models: Dict, 
    scalers: Dict, 
    learned_parameters: Dict,
    total_budget: float = None,
    n_points: int = 50
) -> Dict[Tuple, pd.DataFrame]:
    """
    Generate and store response curves for all channel combinations.
    Now starts from $0 and uses dynamic maximum based on total budget.
    """
    all_curves = {}
    for combo_key in models.keys():
        Modalities, channel = combo_key
        curve = generate_response_curves(
            models=models,
            scalers=scalers,
            learned_parameters=learned_parameters,
            Modalities=Modalities,
            channel=channel,
            total_budget=total_budget,
            n_points=n_points
        )
        if curve is not None:
            all_curves[combo_key] = curve
    print(f"\n   Generated {len(all_curves)} response curves")
    return all_curves

def fit_ML_per_combo(response_ready_data: pd.DataFrame):
    """
    OPTION A: Fit separate ML model per (Modalities, channel) combo.
    Best for B2B with distinct channel behaviors.
    
    Input: Output from prepare_response_curve_data() with adstocked/saturated spend
    Output: Dictionary of trained models per combo
    
    FIXED: Now correctly trains models to predict attributed_conversions instead of clicks
    """
    
    models = {}
    scalers = {}
    
    for (Modalities, channel), group in response_ready_data.groupby(['Modalities', 'channel']):
        if len(group) < 10:  # Need minimum data points
            print(f"Skipping {Modalities}-{channel}: insufficient data ({len(group)} rows)")
            continue
            
        # Features: spend variables + time features
        feature_cols = ['saturated_spend', 'adstocked_spend', 'spend']
        
        # Add time features for seasonality
        group_copy = group.copy()
        group_copy['time'] = pd.to_datetime(group_copy['time'])
        group_copy['month'] = group_copy['time'].dt.month
        group_copy['quarter_month'] = group_copy['time'].dt.month % 3  # Month within quarter
        group_copy['week_of_quarter'] = ((group_copy['time'] - group_copy['time'].dt.to_period('Q').dt.start_time).dt.days // 7)
        
        feature_cols.extend(['month', 'quarter_month', 'week_of_quarter'])
        X = group_copy[feature_cols]
        y = group_copy['clicks']  # Target: attributed conversions (correct!) 
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Store feature names for consistent prediction
        scaler.feature_names_in_ = X.columns.tolist()
        
        # Fit model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)
        
        # Store model and scaler
        combo_key = (Modalities, channel)
        models[combo_key] = model
        scalers[combo_key] = scaler
        
        print(f"Trained model for {Modalities}-{channel}: R² = {model.score(X_scaled, y):.3f} (predicting attributed_conversions)")
    
    return models, scalers

def generate_response_curves(
    models: Dict, 
    scalers: Dict, 
    learned_parameters: Dict,
    Modalities: str, 
    channel: str,
    total_budget: float = None,
    n_points: int = 50
) -> pd.DataFrame:
    """
    Generate response curve for a specific Modalities-channel combination.
    
    Uses the LEARNED adstock/saturation parameters and trained ML model.
    Now starts from $0 and uses dynamic maximum based on total budget.
    
    Input: Trained models, scalers, learned parameters, and combo specification
    Output: DataFrame with spend levels and predicted conversions
    """
    print(f"[RESPONSE CURVES] Generating curve for {Modalities}-{channel}")
    combo_key = (Modalities, channel)
    
    if combo_key not in models:
        print(f"[RESPONSE CURVES] No model found for {Modalities}-{channel}")
        return None
    
    if combo_key not in learned_parameters:
        print(f"[RESPONSE CURVES] No learned parameters found for {Modalities}-{channel}")
        return None
    
    model = models[combo_key]
    scaler = scalers[combo_key]
    params = learned_parameters[combo_key]
    
    # Dynamic spend range: start from $0, maximum based on total budget
    min_spend = 0.0
    if total_budget is not None:
        # Set maximum to 3x the total budget to allow for extreme scenarios
        max_spend = total_budget * 3.0
    else:
        # Fallback to a reasonable maximum if total_budget not provided
        max_spend = 50000.0
    
    # Generate spend levels to test (now starting from $0)
    spend_levels = np.linspace(min_spend, max_spend, n_points)
    
    predictions = []
    
    for spend in spend_levels:
        # Apply transformations using LEARNED parameters
        adstocked_spend = apply_adstock_transformation(pd.Series([spend]), params['adstock_rate']).iloc[0]
        saturated_spend = apply_saturation_curve(pd.Series([adstocked_spend]), params['alpha'], params['gamma']).iloc[0]
        
        # Create feature vector with proper column names (using average time features)
        feature_cols = ['saturated_spend', 'adstocked_spend', 'spend', 'month', 'quarter_month', 'week_of_quarter']
        features = pd.DataFrame([[
            saturated_spend, adstocked_spend, spend,
            6, 1, 2  # Average month, quarter_month, week_of_quarter
        ]], columns=feature_cols)
        
        # Scale and predict
        features_scaled = scaler.transform(features)
        pred_conversions = model.predict(features_scaled)[0]
        
        predictions.append({
            'spend': spend,
            'predicted_conversions': max(0, pred_conversions),  # Ensure non-negative
            'marginal_roi': None  # Will calculate below
        })
    
    # Calculate marginal ROI
    curve_df = pd.DataFrame(predictions)
    curve_df['marginal_conversions'] = curve_df['predicted_conversions'].diff()
    curve_df['marginal_spend'] = curve_df['spend'].diff()
    curve_df['marginal_roi'] = curve_df['marginal_conversions'] / curve_df['marginal_spend']
    
    # print(f"[RESPONSE CURVES] Generated {len(curve_df)} points from ${curve_df['spend'].min():,.0f} to ${curve_df['spend'].max():,.0f}")
    # print(f"[RESPONSE CURVES] Conversion range: {curve_df['predicted_conversions'].min():.2f} - {curve_df['predicted_conversions'].max():.2f}")
    # print(f"[RESPONSE CURVES] Max ROI: {curve_df['roi'].max():.4f}, Max marginal ROI: {curve_df['marginal_roi'].max():.4f}")
    # print(f"[RESPONSE CURVES] Zero spend conversions: {curve_df.iloc[0]['predicted_conversions']:.3f} (should be ~0)")
    
    return curve_df

def optimize_budget_allocation(
    total_budget: float,
    response_curves: Dict[Tuple, pd.DataFrame],
    method: str = 'SLSQP',
) -> Dict:
    """
    Find optimal budget allocation using gradient-free optimization.
    
    Args:
        total_budget: Total budget to allocate across channels
        models: Dictionary of trained ML models per combo
        scalers: Dictionary of feature scalers per combo
        learned_parameters: Dictionary of media parameters per combo
        target_month: Target month for optimization (1-12)
        target_quarter_month: Month within quarter (0-2)
        target_week_of_quarter: Week within quarter (0-12)
        method: Optimization method ('SLSQP', 'COBYLA', or 'differential_evolution')
        bounds_multiplier: Maximum spend per channel as multiple of equal allocation
    
    Returns:
        Dictionary with optimal allocation and predicted results
    """
    
    print(f"\n[BUDGET OPTIMIZATION] Starting optimization with ${total_budget:,.2f} budget")
    # print(f"[BUDGET OPTIMIZATION] Target period: Month {target_month}, Quarter Month {target_quarter_month}, Week {target_week_of_quarter}")
    
    # Get all available channel combinations
    channel_combos = list(response_curves.keys())
    n_channels = len(channel_combos)
    print(f"[BUDGET OPTIMIZATION] Optimizing across {n_channels} channel combinations: {channel_combos}")
    
    if n_channels == 0:
        raise ValueError("No trained models available for optimization")
    
    def create_optimization_objective():
        """Create the objective function that ML models will optimize"""
        
        def objective_function(spend_allocation_vector):
            """
            Objective function: Returns NEGATIVE total conversions (for minimization)

            Args:
                spend_allocation_vector: Array of spend values per channel

            Returns:
                Negative total predicted conversions across all channels
            """
            total_conversions = 0

            for i, combo_key in enumerate(channel_combos):
                allocated_spend = spend_allocation_vector[i]

                if allocated_spend <= 0:
                    continue

                try:
                    # Get the pre-computed response curve for this combo
                    curve = response_curves[combo_key]

                    # Find the predicted conversions for the allocated spend
                    # by interpolating from the response curve (now starts from $0)
                    predicted_conversions = np.interp(
                        allocated_spend,
                        curve['spend'],
                        curve['predicted_conversions']
                    )

                    total_conversions += predicted_conversions

                except Exception as e:
                    print(f"Error predicting for {combo_key}: {e}")
                    continue

            # Return negative for minimization (we want to maximize conversions)
            return -total_conversions
        
        return objective_function
    
    # Create the objective function
    objective = create_optimization_objective()
    
    # Define constraints and bounds
    def budget_constraint(spend_vector):
        """Constraint: Total spend must equal total budget"""
        return total_budget - sum(spend_vector)
    
    # Determine effective channels from response curves
    curve_stats = {}
    for combo_key in channel_combos:
        curve = response_curves.get(combo_key)
        if curve is None or len(curve) == 0:
            curve_stats[combo_key] = {'max_conv': 0.0, 'max_mroi': 0.0, 'effective': False}
            continue
        max_conv = float(np.nanmax(curve['predicted_conversions']))
        # guard against NaNs/infs in marginal_roi
        mroi_series = curve['marginal_roi'].replace([np.inf, -np.inf], np.nan)
        max_mroi = float(np.nanmax(mroi_series)) if mroi_series.notna().any() else 0.0
        effective = (max_conv > 0.0) and (max_mroi > 0.0)
        curve_stats[combo_key] = {'max_conv': max_conv, 'max_mroi': max_mroi, 'effective': effective}

    effective_combos = [ck for ck in channel_combos if curve_stats[ck]['effective']]
    ineffective_combos = [ck for ck in channel_combos if not curve_stats[ck]['effective']]

    # Per-channel spend caps from response curves to avoid extrapolation
    channel_caps = {}
    for ck in channel_combos:
        curve = response_curves.get(ck)
        cap = float(curve['spend'].max()) if (curve is not None and len(curve) > 0) else 0.0
        channel_caps[ck] = cap if curve_stats[ck]['effective'] else 0.0

    # Bounds: method-dependent
    bounds = []
    if method == 'differential_evolution':
        # Use (0,1) fractions per channel; ineffective locked to 0
        for ck in channel_combos:
            if curve_stats[ck]['effective']:
                bounds.append((0.0, 1.0))
            else:
                bounds.append((0.0, 0.0))
    else:
        # SLSQP: spend directly with equality constraint, cap by curve max spend
        for ck in channel_combos:
            bounds.append((0.0, channel_caps[ck]))
    
    # Initial guess: allocate only to effective channels, proportional to conversions at max marginal ROI
    initial_guess = []
    if len(effective_combos) > 0:
        scores = {}
        total_score = 0.0
        for ck in effective_combos:
            curve = response_curves[ck]
            curve_clean = curve.dropna(subset=['marginal_roi'])
            if len(curve_clean) > 0 and curve_clean['marginal_roi'].max() > 0:
                idx = curve_clean['marginal_roi'].idxmax()
            else:
                idx = curve['predicted_conversions'].idxmax()
            score = float(curve.loc[idx, 'predicted_conversions'])
            scores[ck] = max(score, 0.0)
            total_score += scores[ck]
        # raw proportional allocation
        for ck in channel_combos:
            if curve_stats[ck]['effective'] and total_score > 0:
                initial_guess.append(total_budget * (scores[ck] / total_score))
            elif curve_stats[ck]['effective']:
                initial_guess.append(total_budget / len(effective_combos))
            else:
                initial_guess.append(0.0)
        # respect caps
        initial_guess = [min(val, channel_caps[ck]) for val, ck in zip(initial_guess, channel_combos)]
        # normalize to meet total_budget
        s = sum(initial_guess)
        if s > 0:
            scale = total_budget / s
            initial_guess = [val * scale for val in initial_guess]
    else:
        # fallback: equal allocation (should not happen but keeps solver stable)
        initial_guess = [total_budget / n_channels] * n_channels
    
    # Debug summary
    disabled = [(ck[0], ck[1]) for ck in ineffective_combos]
    if disabled:
        print(f"[BUDGET OPTIMIZATION] Disabled {len(disabled)} channels with zero/flat curves: {disabled}")
    
    # Constraints for scipy optimizers
    constraints = [] if method == 'differential_evolution' else [{'type': 'eq', 'fun': budget_constraint}]
    
    # Run optimization
    if method == 'differential_evolution':
        # Global optimization with fraction-based parameterization
        result = differential_evolution(
            objective,
            bounds,
            seed=42,
            maxiter=500, 
            popsize=20,
            tol=1e-6,
            updating='deferred'
        )
    else:
        # Local optimization - faster
        result = minimize(
            objective,
            initial_guess,
            method=method,
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 2000}
        )
    
    if not result.success:
        print(f"[BUDGET OPTIMIZATION] Optimization warning: {result.message}")
    else:
        print(f"[BUDGET OPTIMIZATION] Optimization successful using {method}")
    
    optimal_allocation = result.x
    max_conversions = -result.fun  # Convert back from negative
    print(f"[BUDGET OPTIMIZATION] Optimal allocation found: {max_conversions:.2f} total predicted conversions")

    print("Optimization result lookslike this: ", result)
    
    # Create detailed results
    optimization_results = {
        'total_budget': total_budget,
        'max_predicted_conversions': max_conversions,
        'optimization_success': result.success,
        'optimization_message': result.message,
        'method_used': method,
        'allocation_by_channel': {}
    }
    
    # Calculate detailed metrics per channel
    for i, combo_key in enumerate(channel_combos):
        allocated_spend = optimal_allocation[i]
        spend_percentage = (allocated_spend / total_budget) * 100
        
        # Predict conversions for this allocation
        predicted_conversions = 0.0
        
        if allocated_spend > 0:
            try:
                # Use precomputed response curve to estimate conversions at this spend
                curve = response_curves.get(combo_key)
                if curve is not None and len(curve) > 0:
                    predicted_conversions = float(np.interp(
                        allocated_spend,
                        curve['spend'],
                        curve['predicted_conversions']
                    ))
            except Exception as e:
                print(f"Error calculating metrics for {combo_key}: {e}")
        optimization_results['allocation_by_channel'][combo_key] = {
            'allocated_spend': allocated_spend,
            'spend_percentage': spend_percentage,
            'predicted_conversions': int(predicted_conversions) if allocated_spend >= 1 else 0,
        }
    
    return optimization_results

def analyze_optimization_results(optimization_results: Dict, current_allocation: Dict = None) -> Dict:
    """
    Analyze and display optimization results with actionable insights.
    
    Args:
        optimization_results: Output from optimize_budget_allocation()
        current_allocation: Optional current spend allocation for comparison
    
    Returns:
        Dictionary with analysis insights
    """
    
    print("\n" + "="*70)
    print("BUDGET OPTIMIZATION RESULTS")
    print("="*70)
    
    total_budget = optimization_results['total_budget']
    success = optimization_results['optimization_success']
    method = optimization_results['method_used']

    total_conversions: int = 0
    for _, conv in optimization_results['allocation_by_channel'].items(): 
        total_conversions += conv["predicted_conversions"]

    max_conversions : int = int(total_conversions)
    
    print(f"Total Budget: ${total_budget:,.0f}")
    print(f"Predicted Clicks: {max_conversions:.0f}")
    print(f"Optimization Status: {'✅ Success' if success else '❌ Failed'}")
    print(f"Method Used: {method}")
    
    print(f"\n{'Channel':<25} {'Allocation':<12} {'%':<8} {'Pred Conv':<10}")
    print("-" * 60)
    
    insights = []
    allocations = optimization_results['allocation_by_channel']
    
    # Sort by allocation amount
    sorted_allocations = sorted(
        allocations.items(), 
        key=lambda x: x[1]['allocated_spend'], 
        reverse=True
    )
    
    for combo_key, data in sorted_allocations:
        Modalities, channel = combo_key
        channel_name = f"{Modalities}-{channel}"
        
        allocated = data['allocated_spend']
        percentage = data['spend_percentage']
        pred_conv = data['predicted_conversions']

        print(f"{channel_name:<25} ${allocated:<11,.0f} {percentage:<7.1f}% {pred_conv:<9.1f}")
        
        # Generate insights
        if percentage > 30:
            insights.append(f"🎯 {channel_name}: High allocation ({percentage:.1f}%) - Primary driver")
        elif percentage < 5 and allocated > 0:
            insights.append(f"⚠️  {channel_name}: Low allocation ({percentage:.1f}%) - Consider reallocation")
    
    # Display insights
    if insights:
        print(f"\n{'OPTIMIZATION INSIGHTS:'}")
        print("-" * 30)
        for insight in insights:
            print(insight)
    
    # Comparison with current allocation if provided
    if current_allocation:
        print(f"\n{'ALLOCATION CHANGES:'}")
        print("-" * 20)
        
        for combo_key, data in allocations.items():
            if combo_key in current_allocation:
                current = current_allocation[combo_key]
                optimal = data['allocated_spend']
                change = optimal - current
                change_pct = (change / current * 100) if current > 0 else 0
                
                channel_name = f"{combo_key[0]}-{combo_key[1]}"
                
                if abs(change_pct) > 10:  # Significant change
                    direction = "📈 Increase" if change > 0 else "📉 Decrease"
                    print(f"{direction} {channel_name}: ${change:+,.0f} ({change_pct:+.1f}%)")
    
    return {
        'total_conversions': max_conversions,
        'insights': insights,
        'top_channels': sorted_allocations[:3],
        'optimization_success': success
    }

def run_complete_budget_optimization_pipeline(
    attributed_data: pd.DataFrame,
    total_budget: float,
    optimization_method: str = 'SLSQP'
) -> Tuple[Dict, Dict]:
    """
    Complete pipeline: Feature engineering → ML training → Budget optimization
    
    Args:
        attributed_data: Weekly attributed conversions data
        total_budget: Total budget to optimize
        optimization_method: Optimization algorithm to use
    
    Returns:
        Tuple of (optimization_results, analysis_insights)
    """
    
    print("Running Complete Budget Optimization Pipeline...")
    print("="*60)
    
    # Step 1: Feature Engineering
    print("\n1️⃣ Feature Engineering & Parameter Learning...")
    response_data, learned_parameters = prepare_response_curve_data_production(attributed_data)
    print(f"   Learned parameters for {len(learned_parameters)} channel combinations")
    
    # Step 2: ML Model Training
    print("\n2️⃣ Training ML Models...")
    models, scalers = fit_ML_per_combo(response_data)
    
    print("The strucutre of response data is as follows: ")
    print(f"   Trained {len(models)} ML models")

    # Step 3: Generate response curves per combo (unified step)
    print("\n3️⃣ Generating response curves per combo...")
    response_curves = generate_all_response_curves(models, scalers, learned_parameters, total_budget)

    # Step 4: Curve-based insights (per-combo recommendations)
    print("\n4️⃣ Generating curve-based insights...")
    curve_insights = generate_budget_optimization_insights(response_curves, learned_parameters)

    # Step 5: Budget Optimization (global allocation)
    # print(f"\n5️⃣ Optimizing Budget Allocation (${total_budget:,.0f})...")
    # print(f"   Target Period: Month {target_month}, Quarter Month {target_quarter_month}, Week {target_week_of_quarter}")
    optimization_results = optimize_budget_allocation(
        total_budget=total_budget,
        response_curves=response_curves,
        method=optimization_method
    )

    # Step 6: Optimization analysis
    print("\n6️⃣ Analyzing optimization results...")
    optimization_analysis = analyze_optimization_results(optimization_results)

    return {
        'response_data': response_data,
        'learned_parameters': learned_parameters,
        'models': models,
        'scalers': scalers,
        'response_curves': response_curves,
        'curve_insights': curve_insights,
        'optimization_results': optimization_results,
        'optimization_analysis': optimization_analysis
    }

def generate_budget_optimization_insights(response_curves, learned_parameters):
    """
    Generate actionable budget optimization insights from response curves.
    
    Input: response_curves dict and learned_parameters dict
    Output: Dictionary with optimization recommendations per combo
    """
    insights = {}
    
    print("\n=== BUDGET OPTIMIZATION INSIGHTS ===")
    
    for (Modalities, channel), curve in response_curves.items():
        if curve is None or len(curve) == 0:
            continue
            
        params = learned_parameters.get((Modalities, channel), {})
        
        # Find optimal spend (where marginal ROI is maximized)
        curve_clean = curve.dropna()
        if len(curve_clean) > 5:
            # Find spend level with highest marginal ROI
            max_marginal_idx = curve_clean['marginal_roi'].idxmax()
            optimal_spend = curve_clean.loc[max_marginal_idx, 'spend']
            optimal_conversions = curve_clean.loc[max_marginal_idx, 'predicted_conversions']
            
            # Calculate efficiency metrics
            current_spend = curve_clean['spend'].median()  # Assume current spend is median
            current_conversions = curve_clean.loc[curve_clean['spend'].sub(current_spend).abs().idxmin(), 'predicted_conversions']
            
            spend_efficiency = optimal_conversions / optimal_spend if optimal_spend > 0 else 0
            improvement_potential = (optimal_conversions - current_conversions) / current_conversions if current_conversions > 0 else 0
            
            insights[(Modalities, channel)] = {
                'optimal_spend': optimal_spend,
                'optimal_conversions': optimal_conversions,
                'current_spend_estimate': current_spend,
                'improvement_potential_pct': improvement_potential * 100,
                'spend_efficiency': spend_efficiency,
                'saturation_level': params.get('alpha', 2.0),
                'carryover_effect': params.get('adstock_rate', 0.3),
                'data_quality': params.get('data_quality', 'unknown'),
                'model_performance': params.get('r_squared', 0.0),
                'recommendation': 'increase' if improvement_potential > 0.1 else 'maintain'
            }
            
            print(f"📊 {Modalities}-{channel}:")
            print(f"   Optimal Spend: ${optimal_spend:,.0f}")
            print(f"   Expected Conversions: {optimal_conversions:.1f}")
            print(f"   Improvement Potential: {improvement_potential*100:.1f}%")
            print(f"   Recommendation: {insights[(Modalities, channel)]['recommendation'].upper()}")
    
    return insights

def apply_attribution_weights_to_weekly_data_corrected(
    weekly_data: pd.DataFrame, 
    effects_by_group: Dict[Tuple, MarkovGroupResult]
) -> pd.DataFrame:
    """
    Correct implementation: Apply quarterly attribution weights to weekly data.
    
    Method:
    1. Calculate total quarterly conversions by (Modalities, quarter)
    2. Apply attribution weights to get quarterly attributed conversions per channel
    3. Distribute quarterly attributed conversions back to weekly data proportionally
    """
    
    # Step 1: Calculate quarterly totals by Modalities and quarter
    quarterly_totals = weekly_data.groupby(["Modalities", "quarter"]).agg({
        "conversions": "sum"
    }).reset_index()
    quarterly_totals.rename(columns={"conversions": "total_quarterly_conversions"}, inplace=True)
    
    # Step 2: Convert Markov results to DataFrame
    attribution_rows = []
    for group_key, result in effects_by_group.items():
        Modalities, quarter = group_key
        for channel, weight in result.weights.items():
            attribution_rows.append({
                "Modalities": Modalities,
                "quarter": quarter, 
                "channel": channel,
                "attribution_weight": weight,
                "base_conversion_prob": result.base_conversion_prob,
                "removal_effect": result.removal_effects.get(channel, 0.0)
            })
    
    attribution_df = pd.DataFrame(attribution_rows)
    
    # Step 3: Calculate quarterly attributed conversions per channel
    # This is where we apply the attribution weights correctly
    quarterly_attributed = attribution_df.merge(
        quarterly_totals, 
        on=["Modalities", "quarter"], 
        how="left"
    )
    
    # Apply attribution weights to quarterly totals
    quarterly_attributed["quarterly_attributed_conversions"] = (
        quarterly_attributed["total_quarterly_conversions"] * 
        quarterly_attributed["attribution_weight"]
    )
    
    # Step 4: Calculate channel totals per quarter for proportional distribution
    channel_quarterly_totals = weekly_data.groupby(["Modalities", "quarter", "channel"]).agg({
        "conversions": "sum"
    }).reset_index()
    channel_quarterly_totals.rename(columns={"conversions": "channel_quarterly_conversions"}, inplace=True)
    
    # Step 5: Merge attribution results back to weekly data
    attributed_data = weekly_data.merge(
        quarterly_attributed[["Modalities", "quarter", "channel", 
                            "attribution_weight", "quarterly_attributed_conversions"]], 
        on=["Modalities", "quarter", "channel"], 
        how="left"
    )
    
    # Merge channel quarterly totals
    attributed_data = attributed_data.merge(
        channel_quarterly_totals,
        on=["Modalities", "quarter", "channel"],
        how="left"
    )
    
    # Step 6: Distribute quarterly attributed conversions proportionally to weekly data
    # Each week gets a share proportional to its contribution to the channel's quarterly total
    attributed_data["weekly_proportion"] = (
        attributed_data["conversions"] / 
        attributed_data["channel_quarterly_conversions"].replace(0, 1)
    )
    
    attributed_data["clicks"] = (
        attributed_data["quarterly_attributed_conversions"] * 
        attributed_data["weekly_proportion"]
    )
    
    # Fill missing values
    attributed_data["attribution_weight"] = attributed_data["attribution_weight"].fillna(0.0)
    attributed_data["attributed_conversions"] = attributed_data["attributed_conversions"].fillna(0.0)
    
    # Clean up temporary columns
    attributed_data = attributed_data.drop(columns=[
        "channel_quarterly_conversions", "weekly_proportion", "quarterly_attributed_conversions"
    ])
    
    return attributed_data

def validate_attribution_logic(attributed_data: pd.DataFrame) -> None:
    """
    Validate that attribution logic is working correctly.
    
    Checks:
    1. Sum of attributed conversions per quarter = sum of weekly attributed conversions
    2. Attribution weights are properly applied
    3. No double counting occurs
    """
    
    # Group by Modalities and quarter to check totals
    validation = attributed_data.groupby(["Modalities", "quarter"]).agg({
        "conversions": "sum",
        "attributed_conversions": "sum",
        "attribution_weight": lambda x: x.iloc[0] if len(x.dropna()) > 0 else 0  # Get unique weight
    }).reset_index()
    
    print("=== Attribution Validation ===")
    for _, row in validation.iterrows():
        print(f"Campaign: {row['Modalities']}, Quarter: {row['quarter']}")
        print(f"  Total Conversions: {row['conversions']:.2f}")
        print(f"  Total Attributed: {row['attributed_conversions']:.2f}")
        print(f"  Ratio: {row['attributed_conversions']/row['conversions']:.4f}")
        print()

def run_complete_response_curve_pipeline(attributed_data: pd.DataFrame):
    """
    COMPLETE PIPELINE: Run the full response curve modeling pipeline.
    
    Input: attributed_data with columns:
    - Modalities, channel, spend, attributed_conversions, time
    
    Output: Complete results dictionary with models, curves, and insights
    """
    print("=== STARTING COMPLETE RESPONSE CURVE PIPELINE ===")
    
    # Step 1: Prepare data with learned parameters per combo
    print("\n1. Estimating adstock/saturation parameters per combo...")
    response_data, learned_parameters = prepare_response_curve_data_production(attributed_data)
    
    # Step 2: Train ML models per combo
    print("\n2. Training ML models per combo...")
    models, scalers = fit_ML_per_combo(response_data)
    
    # Step 3: Generate response curves for each combo
    print("\n3. Generating response curves...")
    response_curves = {}
    
    for (Modalities, channel) in learned_parameters.keys():
        if (Modalities, channel) in models:
            curve = generate_response_curves(
                models, scalers, learned_parameters, 
                Modalities, channel, total_budget=None
            )
            if curve is not None:
                response_curves[(Modalities, channel)] = curve
                print(f"✅ Generated curve for {Modalities}-{channel}")
    
    # Step 4: Budget optimization recommendations
    print("\n4. Generating budget optimization insights...")
    optimization_insights = generate_budget_optimization_insights(response_curves, learned_parameters)
    
    return {
        'response_data': response_data,
        'learned_parameters': learned_parameters,
        'models': models,
        'scalers': scalers,
        'response_curves': response_curves,
        'optimization_insights': optimization_insights
    }

def main():
    """Main function for attribution modeling only"""
    df = pd.read_csv(INPUT_CSV)
    df = add_quarter_b2b(df)

    # Step 1: Build paths per Modalities × quarter
    paths_by_group = build_paths(df, ATTRIBUTION_GROUP_FIELDS)

    # Step 2: Compute Markov removal effects per group
    effects_by_group = compute_markov_effects(paths_by_group)

    # Print preview
    for gk, res in effects_by_group.items():
        print(f"\nGroup {gk}:")
        print(f"  Base Conversion Prob = {res.base_conversion_prob:.3f}")
        print(f"  Removal Effects = {res.removal_effects}")
        print(f"  Weights = {res.weights}")

def run_interactive_whatif_analysis(
    response_curves: Dict,
    optimization_results: Dict,
    total_budget: float
) -> Dict:
    """
    Interactive what-if analysis allowing user to define scenarios.
    
    This tool helps you test different budget allocation strategies by:
    1. Setting constraints on specific marketing channels
    2. Comparing results against the optimal baseline
    3. Understanding the impact of different investment strategies
    """
    
    scenarios = []
    scenario_names = []
    
    print("\n" + "="*80)
    print("🎯 INTERACTIVE WHAT-IF ANALYSIS")
    print("="*80)
    
    print("\n📋 WHAT THIS DOES:")
    print("• Test different budget allocation strategies")
    print("• Compare performance against optimal baseline")
    print("• Understand impact of changing channel investments")
    print("• Get insights on budget constraints and trade-offs")
    
    print(f"\n💰 TOTAL BUDGET: ${total_budget:,.0f}")
    print(f"🎯 BASELINE PERFORMANCE: {optimization_results['max_predicted_conversions']:.1f} conversions")
    
    # Show available channels with detailed info
    print("\n📊 AVAILABLE MARKETING CHANNELS:")
    print("-" * 60)
    channels = list(optimization_results['allocation_by_channel'].keys())
    for i, combo in enumerate(channels):
        baseline_data = optimization_results['allocation_by_channel'][combo]
        baseline_spend = baseline_data['allocated_spend']
        baseline_conv = baseline_data['predicted_conversions']
        
        print(f"{i+1:2d}. {combo[0]:12s} - {combo[1]:12s}")
        print(f"     💵 Spend: ${baseline_spend:8,.0f} ({baseline_spend/total_budget*100:5.1f}%)")
        print(f"     📈 Conversions: {baseline_conv:6.1f}")
        print()
    
    print("\n🔧 CONSTRAINT TYPES EXPLAINED:")
    print("• 'min': Set minimum spend (channel gets at least this amount)")
    print("• 'max': Set maximum spend (channel gets at most this amount)")
    print("• 'exact': Set exact spend (channel gets exactly this amount)")
    
    print("\n💡 EXAMPLES:")
    print("• 'Increase Social spend to 20% of budget': Use 'exact' with amount = 20")
    print("• 'Reduce Display spend by half': Use 'max' with amount = 50")
    print("• 'Ensure Search gets at least $10,000': Use 'min' with amount = 10000")
    
    scenario_count = 0
    
    while True:
        scenario_count += 1
        print(f"\n{'='*60}")
        print(f"🎬 SCENARIO #{scenario_count}")
        print(f"{'='*60}")
        
        print("\n📝 SCENARIO SETUP:")
        scenario_name = input("Give your scenario a descriptive name (e.g., 'Increase Social by 50%', or 'done' to finish): ").strip()
        
        if scenario_name.lower() == 'done':
            break
        
        if not scenario_name:
            scenario_name = f"Scenario {scenario_count}"
        
        print(f"\n✅ Scenario: '{scenario_name}'")
        
        # Build constraints for this scenario
        constraints = {}
        
        while True:
            print(f"\n🎯 CHANNEL CONSTRAINT SETUP:")
            print("Available options:")
            print("• Enter channel number (1-{}) to add constraint".format(len(channels)))
            print("• Type 'help' for detailed examples")
            print("• Type 'show' to see current constraints")
            print("• Type 'next' to finish this scenario")
            
            channel_input = input("\nYour choice: ").strip().lower()
            
            if channel_input == 'next':
                break
            elif channel_input == 'help':
                print("\n" + "="*50)
                print("📚 DETAILED EXAMPLES:")
                print("="*50)
                print("\n1️⃣ INCREASE SPENDING:")
                print("   • 'Increase Social to 20% of total budget'")
                print("   → Channel: 1, Constraint: exact, Amount: 20")
                print("   • 'Double Search investment'")
                print("   → Channel: 2, Constraint: exact, Amount: 200")
                
                print("\n2️⃣ DECREASE SPENDING:")
                print("   • 'Cut Display budget in half'")
                print("   → Channel: 3, Constraint: max, Amount: 50")
                print("   • 'Limit Email to maximum $5,000'")
                print("   → Channel: 4, Constraint: max, Amount: 5000")
                
                print("\n3️⃣ MINIMUM GUARANTEES:")
                print("   • 'Ensure Search gets at least $10,000'")
                print("   → Channel: 2, Constraint: min, Amount: 10000")
                print("   • 'Social must have at least 10% of budget'")
                print("   → Channel: 1, Constraint: min, Amount: 10")
                
                print("\n4️⃣ COMBINED CONSTRAINTS:")
                print("   • 'Social between $5,000 and $15,000'")
                print("   → Add min constraint: 5000")
                print("   → Add max constraint: 15000")
                continue
                
            elif channel_input == 'show':
                if constraints:
                    print("\n📋 CURRENT CONSTRAINTS:")
                    for combo, constraint in constraints.items():
                        min_spend = constraint.get('min_spend', 0)
                        max_spend = constraint.get('max_spend', total_budget)
                        print(f"   • {combo[0]}-{combo[1]}: ${min_spend:,.0f} - ${max_spend:,.0f}")
                else:
                    print("\n📋 No constraints added yet")
                continue
            
            try:
                channel_idx = int(channel_input) - 1
                if channel_idx < 0 or channel_idx >= len(channels):
                    print(f"❌ Invalid channel number. Please enter 1-{len(channels)}")
                    continue
                    
                selected_channel = channels[channel_idx]
                
                print(f"\n✅ Selected Channel: {selected_channel[0]} - {selected_channel[1]}")
                baseline_data = optimization_results['allocation_by_channel'][selected_channel]
                baseline_spend = baseline_data['allocated_spend']
                baseline_conv = baseline_data['predicted_conversions']
                
                print(f"📊 Current allocation: ${baseline_spend:,.0f} ({baseline_spend/total_budget*100:.1f}% of budget)")
                print(f"📈 Current conversions: {baseline_conv:.1f}")
                
                # Get constraint type with validation
                while True:
                    constraint_type = input("\nConstraint type (min/max/exact): ").strip().lower()
                    if constraint_type in ['min', 'max', 'exact']:
                        break
                    print("❌ Please enter 'min', 'max', or 'exact'")
                
                # Get amount with better validation
                while True:
                    amount_input = input(f"Amount (in dollars $): ").strip()
                    try:
                        amount = float(amount_input)
                        if amount <= 0:
                            print("❌ Amount must be positive")
                            continue
                        break
                    except ValueError:
                        print("❌ Please enter a valid number")
                
                # Validate amount makes sense
                if amount > total_budget:
                    print(f"⚠️  Warning: Amount (${amount:,.0f}) exceeds total budget (${total_budget:,.0f})")
                    proceed = input("Continue anyway? (y/n): ").lower()
                    if proceed != 'y':
                        continue
                
                # Apply constraint
                if constraint_type == 'exact':
                    constraints[selected_channel] = {
                        'min_spend': amount,
                        'max_spend': amount
                    }
                    print(f"✅ Added EXACT constraint: ${amount:,.0f}")
                elif constraint_type == 'min':
                    constraints[selected_channel] = {
                        'min_spend': amount,
                        'max_spend': total_budget
                    }
                    print(f"✅ Added MINIMUM constraint: ≥${amount:,.0f}")
                elif constraint_type == 'max':
                    constraints[selected_channel] = {
                        'min_spend': 0,
                        'max_spend': amount
                    }
                    print(f"✅ Added MAXIMUM constraint: ≤${amount:,.0f}")
                
                # Show impact preview
                if constraint_type == 'exact':
                    change = amount - baseline_spend
                    change_pct = (change / baseline_spend) * 100 if baseline_spend > 0 else 0
                    if change > 0:
                        print(f"📈 This will INCREASE spend by ${change:,.0f} ({change_pct:+.1f}%)")
                    elif change < 0:
                        print(f"📉 This will DECREASE spend by ${abs(change):,.0f} ({change_pct:+.1f}%)")
                    else:
                        print(f"📊 This keeps spend unchanged")
                
            except (ValueError, IndexError):
                print("❌ Invalid input. Please try again.")
        
        # Run scenario if constraints were added
        if constraints:
            print(f"\n🚀 Running scenario: '{scenario_name}'")
            print("⏳ Optimizing budget allocation with constraints...")
            
            try:
                scenario = run_whatif_scenario(
                    response_curves=response_curves,
                    total_budget=total_budget,
                    channel_constraints=constraints
                )
                scenarios.append(scenario)
                scenario_names.append(scenario_name)
                
                # Show immediate results with detailed channel breakdown
                baseline_conv = optimization_results['max_predicted_conversions']
                scenario_conv = scenario['predicted_conversions']
                impact = scenario_conv - baseline_conv
                impact_pct = (impact / baseline_conv) * 100 if baseline_conv > 0 else 0
                
                print(f"\n📊 SCENARIO RESULTS:")
                print(f"   Baseline conversions: {baseline_conv:.1f}")
                print(f"   Scenario conversions: {scenario_conv:.1f}")
                if impact >= 0:
                    print(f"   📈 Impact: +{impact:.1f} conversions (+{impact_pct:+.1f}%)")
                else:
                    print(f"   📉 Impact: {impact:.1f} conversions ({impact_pct:+.1f}%)")
                
                # Detailed channel-by-channel breakdown
                print(f"\n📋 DETAILED CHANNEL BREAKDOWN:")
                print("-" * 50)
                print(f"{'Channel':<25} {'Old Budget':<12} {'New Budget':<12} {'Budget Change':<15}")
                print("-" * 50)
                
                for channel_key in channels:
                    baseline_data = optimization_results['allocation_by_channel'][channel_key]
                    scenario_data = scenario['allocation_by_channel'][channel_key]
                    
                    baseline_spend = baseline_data['allocated_spend']
                    scenario_spend = scenario_data['allocated_spend']
                    baseline_conv_ch = baseline_data['predicted_conversions']
                    scenario_conv_ch = scenario_data['predicted_conversions']
                    
                    spend_change = scenario_spend - baseline_spend
                    conv_change = scenario_conv_ch - baseline_conv_ch
                    
                    channel_name = f"{channel_key[0]}-{channel_key[1]}"
                    
                    # Format amounts
                    old_budget_str = f"${baseline_spend:,.0f}"
                    new_budget_str = f"${scenario_spend:,.0f}"
                    spend_change_str = f"${spend_change:+,.0f}"
                    conv_change_str = f"{conv_change:+.1f}"
                    
                    print(f"{channel_name:<25} {old_budget_str:<12} {new_budget_str:<12} {spend_change_str:<15}")
                
                print("-" * 100)
                
                # Summary of total changes
                total_spend_change = sum(scenario['allocation_by_channel'][ch]['allocated_spend'] - 
                                       optimization_results['allocation_by_channel'][ch]['allocated_spend'] 
                                       for ch in channels)
                print(f"💰 Total budget reallocation: ${total_spend_change:+,.0f}")
                print(f"📊 Budget utilization: {sum(scenario['allocation_by_channel'][ch]['allocated_spend'] for ch in channels):,.0f} / {total_budget:,.0f}")
                
            except Exception as e:
                print(f"❌ Error running scenario: {str(e)}")
                print("This scenario will be skipped.")
        else:
            print("⚠️  No constraints added. This scenario will be skipped.")
    
    # Final results and visualization
    if scenarios:
        print(f"\n{'='*80}")
        print(f"📊 FINAL SCENARIO COMPARISON")
        print(f"{'='*80}")
        
        # Show detailed comparison table for all scenarios
        print(f"\n📋 COMPREHENSIVE CHANNEL ALLOCATION COMPARISON:")
        print("=" * 120)
        
        # Create header
        header = f"{'Channel':<25}"
        header += f"{'Baseline':<18}"
        for name in scenario_names:
            header += f"{name[:16]:<18}"
        print(header)
        print("-" * 130)
        
        # Show spend allocation for each channel
        for channel_key in channels:
            baseline_spend = optimization_results['allocation_by_channel'][channel_key]['allocated_spend']
            baseline_conv = optimization_results['allocation_by_channel'][channel_key]['predicted_conversions']
            
            row = f"{channel_key[0]}-{channel_key[1]:<20}"
            row += f"${baseline_spend:,.0f} ({baseline_conv:.1f})"
            
            
            for i, scenario in enumerate(scenarios):
                scenario_spend = scenario['allocation_by_channel'][channel_key]['allocated_spend']
                scenario_conv = scenario['allocation_by_channel'][channel_key]['predicted_conversions']
                
                # Format as: $Budget (Conversions)
                row += f"${scenario_spend:,.0f} ({scenario_conv:.1f})"
                
            print(row)
        
        print("-" * 130)
        
        # Show total conversions summary
        print(f"\n🎯 TOTAL CONVERSIONS SUMMARY:")
        print("-" * 60)
        print(f"{'Scenario':<25} {'Total Conversions':<18} {'Change':<15}")
        print("-" * 60)
        
        baseline_conv = optimization_results['max_predicted_conversions']
        print(f"{'Baseline (Optimal)':<25} {baseline_conv:<18.1f} {'0.0':<15}")
        
        for name, scenario in zip(scenario_names, scenarios):
            scenario_conv = scenario['predicted_conversions']
            change = scenario_conv - baseline_conv
            change_pct = (change / baseline_conv) * 100 if baseline_conv > 0 else 0
            change_str = f"{change:+.1f} ({change_pct:+.1f}%)"
            print(f"{name:<25} {scenario_conv:<18.1f} {change_str:<15}")
        
        print("-" * 60)
        
        comparison = compare_scenarios(
            baseline_results=optimization_results,
            scenario_results=scenarios,
            scenario_names=scenario_names
        )
        
        # Visualize
        print("\n📈 Generating visualization...")
        detailed_csv_data = []
        
        # Add baseline data
        for channel_key in channels:
            baseline_data = optimization_results['allocation_by_channel'][channel_key]
            detailed_csv_data.append({
                'scenario': 'Baseline (Optimal)',
                'channel_modality': channel_key[0],
                'channel_name': channel_key[1],
                'allocated_spend': baseline_data['allocated_spend'],
                'predicted_conversions': baseline_data['predicted_conversions'],
                'spend_percentage': (baseline_data['allocated_spend'] / total_budget) * 100,
                'total_conversions': optimization_results['max_predicted_conversions']
            })
        
        # Add scenario data
        for scenario_name, scenario in zip(scenario_names, scenarios):
            for channel_key in channels:
                scenario_data = scenario['allocation_by_channel'][channel_key]
                baseline_data = optimization_results['allocation_by_channel'][channel_key]
                
                detailed_csv_data.append({
                    'scenario': scenario_name,
                    'channel_modality': channel_key[0],
                    'channel_name': channel_key[1],
                    'allocated_spend': scenario_data['allocated_spend'],
                    'predicted_conversions': scenario_data['predicted_conversions'],
                    'spend_percentage': (scenario_data['allocated_spend'] / total_budget) * 100,
                    'total_conversions': scenario['predicted_conversions'],
                    'budget_change': scenario_data['allocated_spend'] - baseline_data['allocated_spend'],
                    'conversion_change': scenario_data['predicted_conversions'] - baseline_data['predicted_conversions'],
                    'budget_change_pct': ((scenario_data['allocated_spend'] - baseline_data['allocated_spend']) / baseline_data['allocated_spend'] * 100) if baseline_data['allocated_spend'] > 0 else 0,
                    'conversion_change_pct': ((scenario_data['predicted_conversions'] - baseline_data['predicted_conversions']) / baseline_data['predicted_conversions'] * 100) if baseline_data['predicted_conversions'] > 0 else 0
                })
        
        # Save to CSV
        detailed_df = pd.DataFrame(detailed_csv_data)
        detailed_csv_filename = f'results\\whatif_detailed_results_for_{total_budget}.csv'
        detailed_df.to_csv(detailed_csv_filename, index=False)
        
        comparison.to_csv(f'results\\whatif_scenario_comparison_for_{total_budget}.csv', index=False)
        print("\n💾 Results saved:")
        print("   • 'whatif_scenarios.png' - Visual comparison charts")
        print("   • 'whatif_scenario_comparison.csv' - Summary comparison data")
        print("   • 'whatif_detailed_results.csv' - Detailed channel-level results")
        
        return {
            'scenarios': scenarios,
            'names': scenario_names,
            'comparison': comparison
        }
    else:
        print("\n⚠️  No scenarios were created. Nothing to compare.")
        return {
            'scenarios': [],
            'names': [],
            'comparison': None
        }

from datetime import datetime

import os
import pandas as pd
import streamlit as st
from datetime import datetime


# ----------------------------------------
# Initialize Session State
# ----------------------------------------
def initialize_session_state():
    """Initialize all session state variables on first run"""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        st.session_state.optimization_completed = False
        st.session_state.results_full = None
        st.session_state.optimization_results = None
        st.session_state.response_curves = None
        st.session_state.results_total_budget = None
        st.session_state.chat_history = []
        st.session_state.df_display = None
        st.session_state.current_budget = None

initialize_session_state()

# ----------------------------------------
# Streamlit Page Setup
# ----------------------------------------
st.set_page_config(
    page_title="Intelligent Marketing Budget Optimizer",
    page_icon="📊",
    layout="wide"
)

col1, col2 = st.columns([4, 1])
with col1: 
    st.title("Intelligent Marketing Budget Optimizer")
with col2: 
    st.image("./static/logo-without-background.png", width=250)

# ----------------------------------------
# Sidebar Configuration
# ----------------------------------------
with st.sidebar:
    st.markdown("""
    <style>
        .stNumberInput [data-testid="InputInstructions"] {
            display: none;
        }
    </style>
    """, unsafe_allow_html=True)

    total_budget = st.number_input(
        "Total Budget ($)",
        min_value=1500,
        max_value=6000,
        value=st.session_state.get('current_budget', 3000),
        step=200,
        key='budget_input'
    )
    
    # Detect budget change and store in session state
    if 'current_budget' not in st.session_state:
        st.session_state.current_budget = total_budget
        st.session_state.budget_changed = False
    else:
        if st.session_state.current_budget != total_budget:
            st.session_state.budget_changed = True
            st.session_state.current_budget = total_budget
            st.session_state.optimization_completed = False
            st.session_state.df_display = None
            st.session_state.results_full = None
        else:
            st.session_state.budget_changed = False

    optimize_button = st.button("Optimize Budget", type="primary")

# ----------------------------------------
# Load Campaign Data (only once)
# ----------------------------------------
@st.cache_data
def load_campaign_data():
    """Load and validate campaign data - cached to avoid reloading"""
    CSV_FILE = os.getenv("CSV_FILE", "campaign_data.csv")
    campaign_data_path = os.path.join(os.path.dirname(__file__), "data", CSV_FILE)
    
    if not os.path.exists(campaign_data_path):
        st.error(f"❌ CSV file not found at: {campaign_data_path}")
        st.stop()
    
    campaign_data = pd.read_csv(campaign_data_path)
    
    # Validate columns
    required_columns = [
        "Modalities", "channel", "time", "spend", "impressions",
        "clicks", "conversions", "leads"
    ]
    missing = [c for c in required_columns if c not in campaign_data.columns]
    if missing:
        st.error(f"❌ Missing required columns: {', '.join(missing)}")
        st.stop()
    
    # Parse time
    if not pd.api.types.is_datetime64_any_dtype(campaign_data["time"]):
        campaign_data["time"] = pd.to_datetime(campaign_data["time"], errors="coerce")
    campaign_data = campaign_data.dropna(subset=["time"])
    
    return campaign_data

campaign_data = load_campaign_data()

# ----------------------------------------
# Display Summary
# ----------------------------------------
col1, col2 = st.columns(2)
col1.metric("Modalities", campaign_data["Modalities"].nunique())
col2.metric("Channels", campaign_data["channel"].nunique())

# ----------------------------------------
# Run Optimization (with proper state management)
# ----------------------------------------
if optimize_button or st.session_state.optimization_completed:
    
    # Only run optimization if button clicked OR budget changed
    if optimize_button or st.session_state.budget_changed:
        with st.spinner("Running optimization..."):
            try:
                file_path = rf".\cache\budget\results_for_{total_budget}.pkl"

                # Check if we have valid cached results for this exact budget
                results = None
                if (st.session_state.results_total_budget == total_budget 
                    and st.session_state.results_full is not None
                    and not st.session_state.budget_changed):
                    results = st.session_state.results_full
                    #st.info("✅ Using cached results for this budget")
                elif os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                    try:
                        with open(file_path, "rb") as fp:
                            results = pickle.load(fp)
                        #st.info("✅ Loaded results from disk cache")
                    except Exception as e:
                        st.warning(f"⚠️ Cache file corrupted, re-running optimization... ({e})")
                        results = None

                # Run optimization if no valid cache
                if results is None:
                    st.info("🔄 Running fresh optimization...")
                    weekly_data = prepare_weekly_data_for_attribution(campaign_data)
                    results = run_complete_budget_optimization_pipeline(
                        attributed_data=weekly_data,
                        total_budget=total_budget,
                        optimization_method="SLSQP"
                    )
                    # Save to disk
                    os.makedirs(os.path.dirname(file_path), exist_ok=True)
                    with open(file_path, 'wb') as fp:
                        pickle.dump(results, fp)

                # Store in session state
                optimization_results = results.get("optimization_results", {})
                response_curves = results.get("response_curves", {})
                
                st.session_state.results_full = results
                st.session_state.optimization_results = optimization_results
                st.session_state.response_curves = response_curves
                st.session_state.results_total_budget = total_budget
                st.session_state.optimization_completed = True
                st.session_state.budget_changed = False  # Reset flag after processing
                st.session_state.df_display = None  # Clear display to force recalculation
                # Persist allocations for reuse
                st.session_state.allocations = optimization_results.get("allocation_by_channel", {})

                st.success(f"✅ Optimization complete for ${total_budget:,.0f}")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.exception(e)
                st.stop()

    # ----------------------------------------
    # Prepare Table (force recalculation on budget change)
    # ----------------------------------------
    if (st.session_state.df_display is None or 
        st.session_state.get('last_displayed_budget') != total_budget):
        # Read allocations from session_state to ensure it's defined
        allocations = st.session_state.get('allocations')
        if allocations is None:
            opt_res = st.session_state.get('optimization_results', {})
            allocations = opt_res.get('allocation_by_channel', {})
            st.session_state.allocations = allocations
        if not allocations:
            st.warning("No allocations available. Please run optimization.")
            st.stop()
        
        df = pd.DataFrame([
            {
                "Channel": f"{mod}-{chan}",
                "Allocation": data["allocated_spend"],
                "Total Budget (%)": data["spend_percentage"],
                "Clicks": data["predicted_conversions"]
            }
            for (mod, chan), data in allocations.items()
        ])
        
        df = df.sort_values("Allocation", ascending=False).reset_index(drop=True)
        
        # Prepare display version
        df_display = df.copy()
        df_display["Allocation"] = df_display["Allocation"].round(0).astype(int)
        df_display["Total Budget (%)"] = df_display["Total Budget (%)"].round(1)
        df_display["Clicks"] = df_display["Clicks"].round(0).astype(int)
        
        st.session_state.df_display = df_display
        st.session_state.last_displayed_budget = total_budget
    else:
        df_display = st.session_state.df_display

    df_sorted_alloc = df_display.sort_values(by="Allocation", ascending=False)
    df_sorted_clicks = df_display.sort_values(by="Clicks", ascending=False)

    # --- Pretty DataFrame ---
    st.markdown("### Optimized Allocation Results")
    st.dataframe(
    df_display,
    column_config={
        "Channel": "𝗖𝗵𝗮𝗻𝗻𝗲𝗹",
        "Allocation": st.column_config.NumberColumn("𝗔𝗹𝗹𝗼𝗰𝗮𝘁𝗶𝗼𝗻", format="$%d"),
        "Total Budget (%)": st.column_config.NumberColumn("𝗧𝗼𝘁𝗮𝗹 𝗕𝘂𝗱𝗴𝗲𝘁 (%)", format="%.1f%%"),
        "Clicks": st.column_config.NumberColumn("𝗣𝗿𝗲𝗱𝗶𝗰𝘁𝗲𝗱 𝗖𝗹𝗶𝗰𝗸𝘀", format="%d"),
    },
    hide_index=True,
    use_container_width=True,
    height=400
)

    # --- Charts ---
    st.subheader("Allocation Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Budget Allocation ($)**")
        st.bar_chart(df_sorted_alloc.set_index("Channel")["Allocation"])

    with col2: 
        st.markdown("**Allocated Budget vs Predicted Clicks**")
        
        scatter_data = df_sorted_alloc[["Channel", "Allocation", "Clicks"]]
        
        st.scatter_chart(
            scatter_data,
            x="Allocation",
            y="Clicks",
            color="Channel"
        )
    with col3:
        st.markdown("**Predicted Clicks**")
        st.bar_chart(df_sorted_clicks.set_index("Channel")["Clicks"])

    # ----------------------------------------
    # Summary metrics
    # ----------------------------------------
    total_conversions = df_display["Clicks"].sum()
    col1, col2 = st.columns(2)
    col1.metric("Total Budget", f"${total_budget:,.0f}")
    col2.metric("Predicted clicks", f"{total_conversions:,.0f}")

    # ----------------------------------------
    # CSV Download
    # ----------------------------------------
    csv_data = df_display.to_csv(index=False)
    st.download_button(
        label="💾 Download Results as CSV",
        data=csv_data,
        file_name=f"budget_allocation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

# ----------------------------------------
# Chat for What-If Analysis & Results Exploration (LLM-Powered)
# ----------------------------------------

# Initialize chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

def get_available_channels_list(optimization_results: Dict) -> str:
    """Get formatted list of available channels for LLM"""
    channels = []
    for (mod, chan) in optimization_results.get("allocation_by_channel", {}).keys():
        channels.append(f"{mod}-{chan}")
    return "\n".join([f"- {ch}" for ch in sorted(channels)])

def parse_user_intent_with_llm(user_message: str, optimization_results: Dict, total_budget: float) -> Dict:
    """Use LLM to intelligently parse user intent and extract budget allocations"""
    
    if not genai or not os.getenv("GEMINI_API_KEY"):
        return {"intent": "no_api", "message": "Gemini API not configured"}
    
    try:
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        model = genai.GenerativeModel("gemini-2.0-flash-exp")
        
        available_channels = get_available_channels_list(optimization_results)
        
        prompt = f"""You are a budget allocation parser. Analyze the user's message and determine their intent.

AVAILABLE CHANNELS:
{available_channels}

TOTAL BUDGET: ${total_budget:,.2f}

USER MESSAGE: "{user_message}"

Your task:
1. Determine if this is a QUESTION about results or a WHAT-IF scenario request
2. If it's a WHAT-IF scenario, extract channel names and budget amounts
3. Return a JSON response

RESPONSE FORMAT:

For QUESTIONS (user asking about the optimization results):
{{
  "intent": "question",
  "question_type": "comparison" | "performance" | "specific_channel" | "general",
  "channels_mentioned": ["channel names if any"],
  "original_question": "the user's question"
}}

For WHAT-IF scenarios (user wants to reallocate budgets):
{{
  "intent": "whatif",
  "allocations": [
    {{
      "channel_modality": "exact modality name",
      "channel_name": "exact channel name", 
      "amount": numeric_value
    }}
  ],
  "total_requested": sum_of_all_amounts,
  "explanation": "brief explanation of what you extracted"
}}

IMPORTANT RULES:
- Channel names MUST match EXACTLY from the available channels list above
- If user says "Social" or "PPC", find the matching channel from the list
- Amounts can be written as: "$500", "500", "500 dollars", "0.5k", etc.
- If intent is unclear, use "question" and ask for clarification
- For what-if scenarios, extract ALL mentioned channel allocations
- Be flexible with channel name matching (e.g., "LinkedIn" matches "Large Molecule-Linkedin Organic")

RETURN ONLY THE JSON, NO OTHER TEXT."""

        response = model.generate_content(prompt)
        response_text = response.text.strip()
        
        # Extract JSON from response (handle markdown code blocks)
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        parsed = json.loads(response_text)
        return parsed
        
    except Exception as e:
        return {
            "intent": "error",
            "message": f"Error parsing intent: {str(e)}",
            "raw_response": response_text if 'response_text' in locals() else None
        }

def convert_parsed_allocations_to_constraints(parsed_allocations: list, optimization_results: Dict) -> Dict:
    """Convert LLM-parsed allocations to constraint format"""
    constraints = {}
    
    # Build flexible channel mapping
    channel_map = {}
    for (mod, chan) in optimization_results.get("allocation_by_channel", {}).keys():
        key = (mod, chan)
        channel_map[f"{mod}-{chan}".lower()] = key
        channel_map[chan.lower()] = key
        channel_map[mod.lower()] = key
        # Also without spaces/dashes
        channel_map[f"{mod}{chan}".lower().replace(" ", "").replace("-", "")] = key
    
    for alloc in parsed_allocations:
        channel_modality = alloc.get("channel_modality", "").lower()
        channel_name = alloc.get("channel_name", "").lower()
        amount = float(alloc.get("amount", 0))
        
        if amount <= 0:
            continue
        
        # Try to find matching channel
        matched_key = None
        
        # Try exact match
        full_name = f"{channel_modality}-{channel_name}".lower()
        if full_name in channel_map:
            matched_key = channel_map[full_name]
        elif channel_name in channel_map:
            matched_key = channel_map[channel_name]
        elif channel_modality in channel_map:
            matched_key = channel_map[channel_modality]
        
        if matched_key:
            constraints[matched_key] = {
                'min_spend': amount,
                'max_spend': amount
            }
    
    return constraints

def build_optimization_context(optimization_results: Dict, total_budget: float) -> str:
    """Build comprehensive context about optimization results for LLM"""
    if not optimization_results or not optimization_results.get("allocation_by_channel"):
        return "No optimization results available."
    
    allocations = optimization_results["allocation_by_channel"]
    # total_conversions = optimization_results.get("max_predicted_conversions", 0)
    total_conversions: int = 0 
    for _, data in allocations.items():
        total_conversions += data['predicted_conversions']
    
    # Sort by different metrics
    sorted_by_spend = sorted(allocations.items(), key=lambda x: x[1]['allocated_spend'], reverse=True)
    sorted_by_conversions = sorted(allocations.items(), key=lambda x: x[1]['predicted_conversions'], reverse=True)
    
    context = f"""
BUDGET OPTIMIZATION SUMMARY
==========================
Total Budget: ${total_budget:,.0f}
Total Predicted Clicks: {total_conversions:,.0f}
Number of Channels: {len(allocations)}

TOP 5 CHANNELS BY BUDGET ALLOCATION:
"""
    for i, ((mod, chan), data) in enumerate(sorted_by_spend[:5], 1):
        context += f"""
{i}. {mod}-{chan}
   - Budget: ${data['allocated_spend']:,.0f} ({data['spend_percentage']:.1f}% of total)
   - Predicted Clicks: {data['predicted_conversions']:.0f}
"""
    
    context += "\nTOP 5 CHANNELS BY PREDICTED CLICKS:\n"
    for i, ((mod, chan), data) in enumerate(sorted_by_conversions[:5], 1):
        context += f"{i}. {mod}-{chan}: {data['predicted_conversions']:.0f} clicks (${data['allocated_spend']:,.0f} budget)\n"
    
    context += "\nALL CHANNELS COMPLETE DATA:\n"
    for (mod, chan), data in sorted_by_spend:
        context += f"- {mod}-{chan}: ${data['allocated_spend']:,.0f}, {data['predicted_conversions']:.0f} clicks\n"
    
    return context

st.markdown("### Chat: Explore Results & Run What-If Scenarios")

# Only show chat if optimization has been completed
if st.session_state.optimization_completed and st.session_state.optimization_results:
    
    # Show helpful info box
    if len(st.session_state.chat_history) == 0:
        st.info("""
**What can I help you with?**

📊 **Ask Us:**
- "Compare the channel performances"
- "How much are we investing on Social channels?"
- "What if I set the budget for API-PPC Ads to 40\$"
- "What if I set the budget for mAbs-PPC Ads to 30\$"
- "If Oral Solid Dose-PPC Ads has received the highest clicks, why has it not received the highest budget?"

💡 The AI understands natural language - just describe what you want!
        """)
    
    # Render chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # Chat input
    user_msg = st.chat_input("Ask anything about the results or describe a budget scenario...")
    
    if user_msg:
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        
        with st.chat_message("user"):
            st.markdown(user_msg)
        
        cached_reply = read_cached_response(user_msg)
        assistant_reply = ""
        parsed_intent = {}

        if cached_reply is None:
            # Use LLM to parse intent only when we don't have a cached response
            with st.spinner("Understanding your request..."):
                parsed_intent = parse_user_intent_with_llm(
                    user_msg,
                    st.session_state.optimization_results,
                    st.session_state.results_total_budget
                )

            # Handle based on intent
            if parsed_intent.get("intent") == "no_api":
                assistant_reply = """
⚠️ **Gemini API Not Configured**

To use this intelligent chat interface, please set the `GEMINI_API_KEY` environment variable.

Without the API, I can only process simple structured commands.
"""
            
            elif parsed_intent.get("intent") == "error":
                assistant_reply = f"""
❌ **Error Understanding Request**

{parsed_intent.get('message', 'Unknown error')}

Please try rephrasing your request. Examples:
- "Allocate $500 to Social-PPC"
- "Which channel performs best?"
"""
            
            elif parsed_intent.get("intent") == "whatif":
                # This is a what-if scenario
                allocations = parsed_intent.get("allocations", [])
                
                if not allocations:
                    assistant_reply = """
I understood you want to run a what-if scenario, but I couldn't extract specific channel allocations.

**Please specify channels and amounts, for example:**
- "Allocate $500 to Social-PPC and $300 to Search-Organic"
- "Set LinkedIn to 1000 and Display to 800"
"""
                else:
                    # Convert to constraints format
                    constraints = convert_parsed_allocations_to_constraints(
                        allocations,
                        st.session_state.optimization_results
                    )
                    
                    if not constraints:
                        assistant_reply = f"""
I understood you want to allocate budgets, but I couldn't match the channel names to our available channels.

**You mentioned:** {parsed_intent.get('explanation', 'N/A')}

**Available channels include:**
{get_available_channels_list(st.session_state.optimization_results)[:500]}...

Please use channel names from the list above.
"""
                    else:
                        # Validate and run what-if
                        total_allocated = sum(c['min_spend'] for c in constraints.values())
                        total_budget = st.session_state.results_total_budget
                        
                        if total_allocated > total_budget:
                            assistant_reply = f"""
⚠️ **Budget Exceeded**

Your allocations total **${total_allocated:,.2f}**, which exceeds the available budget of **${total_budget:,.2f}**.

**Your requested allocations:**
"""
                            for (mod, chan), constraint in constraints.items():
                                assistant_reply += f"\n- {mod}-{chan}: ${constraint['min_spend']:,.2f}"
                            
                            assistant_reply += f"\n\nPlease reduce your allocations by **${total_allocated - total_budget:,.2f}**."
                        
                        else:
                            with st.spinner("🔄 Running what-if analysis..."):
                                try:
                                    scenario = run_whatif_scenario(
                                        response_curves=st.session_state.response_curves,
                                        total_budget=total_budget,
                                        channel_constraints=constraints
                                    )
                                    
                                    # Compare with baseline
                                    total_conversions: int = 0
                                    
                                    for (mod, chan), data in st.session_state.optimization_results['allocation_by_channel'].items():
                                        total_conversions += data['predicted_conversions']
                                    
                                    total_scenario_conversions: int = 0
                                    # print("Scenario: ", scenario)
                                    for (mod, chan), data in scenario['allocation_by_channel'].items():
                                        if data["allocated_spend"] >= 1: 
                                            total_scenario_conversions += data['predicted_conversions']
                                    
                                    baseline_clicks = total_conversions
                                    scenario_clicks = total_scenario_conversions
                                    click_diff = scenario_clicks - baseline_clicks
                                    click_diff_pct = (click_diff / baseline_clicks * 100) if baseline_clicks > 0 else 0
                                    
                                    # Build response
                                    assistant_reply = f"""
## What-If Analysis Results

**I understood your request:** {parsed_intent.get('explanation', 'Budget reallocation')}

### Your Fixed Allocations
"""
                                    for (mod, chan), constraint in constraints.items():
                                        baseline_alloc = st.session_state.optimization_results['allocation_by_channel'][(mod, chan)]['allocated_spend']
                                        change = constraint['min_spend'] - baseline_alloc
                                        assistant_reply += f"- **{mod}-{chan}**: ${constraint['min_spend']:,.2f} (baseline: ${baseline_alloc:,.2f}, change: {change:+,.0f})\n"
                                    
                                    assistant_reply += f"""

### Performance Comparison
| Metric | Baseline | Your Scenario | Change |
|--------|----------|---------------|--------|
| **Total Clicks** | {baseline_clicks:,.0f} | {scenario_clicks:,.0f} | {click_diff:+,.0f} ({click_diff_pct:+.1f}%) |

### Complete Optimized Allocation
*(Unspecified channels were optimally allocated with remaining ${total_budget - total_allocated:,.2f})*

"""
                                    # Show all channels
                                    sorted_scenario = sorted(
                                        scenario['allocation_by_channel'].items(),
                                        key=lambda x: x[1]['allocated_spend'],
                                        reverse=True
                                    )
                                    
                                    for (mod, chan), data in sorted_scenario:
                                        baseline_data = st.session_state.optimization_results['allocation_by_channel'][(mod, chan)]
                                        spend_change = data['allocated_spend'] - baseline_data['allocated_spend']
                                        click_change = data['predicted_conversions'] - baseline_data['predicted_conversions']
                                        if data["allocated_spend"] < 1 and spend_change < 1: 
                                            click_change = 0.0
                                            data["predicted_conversions"] = 0.00
                                            data["spend_percentage"] = 0.00
                                        
                                        change_indicator = ""
                                        if (mod, chan) in constraints:
                                            change_indicator = " 🔒 (Fixed)"
                                        elif abs(spend_change) > 1:
                                            change_indicator = " 📈" if spend_change > 0 else " 📉"
                                        
                                        assistant_reply += f"""
**{mod}-{chan}**{change_indicator}
- Budget: ${data['allocated_spend']:,.2f} ({data['spend_percentage']:.0f}%)
- Clicks: {data['predicted_conversions']:.0f} (Δ {click_change:+.0f})
"""
                                    
                                    # Add insights
                                    if click_diff < -10:
                                        assistant_reply += f"""

### 💡 Insights
⚠️ This reallocation results in **{abs(click_diff):.0f} fewer clicks** than the optimal baseline. The constraints you set may be limiting performance.
"""
                                    elif click_diff > 10:
                                        assistant_reply += f"""

### 💡 Insights
✅ Excellent! This allocation performs **{click_diff:.0f} clicks better** than the baseline. Your constraints align well with high-performing channels.
"""
                                    else:
                                        assistant_reply += f"""

### 💡 Insights
📊 This allocation performs very similarly to the baseline (-{abs(click_diff):.0f} clicks). Your constraints are well-balanced.
"""
                                
                                except Exception as e:
                                    assistant_reply = f"❌ **Error running analysis:** {str(e)}"

            elif parsed_intent.get("intent") == "question":
                # This is a question about results
                with st.spinner("Analyzing the data..."):
                    try:
                        print("Optimization results: ", st.session_state.optimization_results)

                        context = build_optimization_context(
                            st.session_state.optimization_results,
                            st.session_state.results_total_budget
                        )

                        print("context: ", context)
                        
                        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
                        model = genai.GenerativeModel("gemini-2.5-flash")
                        
                        prompt = f"""You are an expert marketing budget optimization analyst. Answer the user's question using the optimization data provided.

OPTIMIZATION DATA:
{context}

USER QUESTION: {user_msg}

INSTRUCTIONS:
1. Answer directly and specifically using the data
2. Provide exact numbers, channel names, and percentages
3. Use tables for comparisons
4. Format in markdown for readability
5. Be concise but thorough
6. If comparing channels, show side-by-side data
7. If asked about performance, discuss both spend and predicted outcomes
8. Highlight key insights
9. When providing tabular output, include only the columns explicitly requested.
For example, if asked about budget allocations, output only budget allocation data — do not include any additional columns such as predicted clicks.
10. Do not use the term conversions. Replace the term conversions with clicks.
11. Numerical values should not have floating points in your answers.  
12. Ensure that the markdown generated is syntactically correct.  Double check the output.  
13. You MUST make the markdown appealing to the eyes of the user. 

Answer:"""
                        
                        response = model.generate_content(prompt)
                        assistant_reply = response.text.strip() if hasattr(response, "text") and response.text else "I couldn't generate a response."
                        
                    except Exception as e:
                        assistant_reply = f"❌ Error: {str(e)}\n\nPlease refer to the data tables above for detailed information."

            else:
                assistant_reply = "I'm not sure what you're asking. Could you please rephrase? You can ask questions about the optimization results or request a what-if scenario."

        else:
            with st.spinner("Analyzing the data..."):
                time.sleep(5)
                assistant_reply = cached_reply

        if cached_reply is None and assistant_reply:
            write_cached_response(user_msg, assistant_reply)
        
        # Add assistant reply to history
        st.session_state.chat_history.append({"role": "assistant", "content": assistant_reply})
        
        with st.chat_message("assistant"):
            st.markdown(assistant_reply)
        
        st.rerun()
    
    # Clear chat button
    col1, col2 = st.columns([1, 5])
    with col1:
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

else:
    st.info("👆 Please run the optimization first (set budget and click 'Optimize Budget' in the sidebar)")
    
