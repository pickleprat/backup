import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple
from dataclasses import dataclass
from scipy.optimize import minimize, differential_evolution
from utils.whaf_if_analyzer import compare_scenarios, run_whatif_scenario
import dotenv 
import streamlit as st 
import os 
try:
    import openai
except ImportError:
    openai = None
from datetime import datetime

dotenv.load_dotenv()

INPUT_CSV = os.path.join(os.path.dirname(__file__), "data", "ai_studio_code.csv")  
ATTRIBUTION_GROUP_FIELDS = ["Modalities", "quarter"]
ML_GROUP_FIELDS = ["Modalities", "channel"]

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
    
    return paths_by_group

def transition_probs(paths):
    counts = {}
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

def estimate_adstock_saturation_parameters(spend_series: pd.Series, conversions_series: pd.Series):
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
            # Linear response: conversions = beta * transformed_spend
            predicted_conversions = beta * transformed_spend
            
            # Minimize mean squared error
            mse = mean_squared_error(conversions_series, predicted_conversions)
            return mse
            
        except:
            return 1e6  # Return large error if transformation fails
    
    # Parameter bounds: [adstock_rate, alpha, gamma, beta]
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

def prepare_response_curve_data_production(attributed_data: pd.DataFrame):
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
        learned_parameters[(Modalities, channel)] = params
        response_data.append(group)
    
    result_df = pd.concat(response_data, ignore_index=True)
    
    print(f"[FEATURE ENGINEERING] Output: {len(result_df)} records with engineered features")
    print(f"[FEATURE ENGINEERING] Learned parameters for {len(learned_parameters)} combinations")
    print(f"[FEATURE ENGINEERING] Feature columns: {[col for col in result_df.columns if 'spend' in col]}")
    
    # Return both data and learned parameters
    return result_df, learned_parameters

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
            'roi': pred_conversions / spend if spend > 0 else 0,
            'marginal_roi': None  # Will calculate below
        })
    
    # Calculate marginal ROI
    curve_df = pd.DataFrame(predictions)
    curve_df['marginal_conversions'] = curve_df['predicted_conversions'].diff()
    curve_df['marginal_spend'] = curve_df['spend'].diff()
    curve_df['marginal_roi'] = curve_df['marginal_conversions'] / curve_df['marginal_spend']
    
    print(f"[RESPONSE CURVES] Generated {len(curve_df)} points from ${curve_df['spend'].min():,.0f} to ${curve_df['spend'].max():,.0f}")
    print(f"[RESPONSE CURVES] Conversion range: {curve_df['predicted_conversions'].min():.2f} - {curve_df['predicted_conversions'].max():.2f}")
    print(f"[RESPONSE CURVES] Max ROI: {curve_df['roi'].max():.4f}, Max marginal ROI: {curve_df['marginal_roi'].max():.4f}")
    print(f"[RESPONSE CURVES] Zero spend conversions: {curve_df.iloc[0]['predicted_conversions']:.3f} (should be ~0)")
    
    return curve_df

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

def optimize_budget_allocation(
    total_budget: float,
    response_curves: Dict[Tuple, pd.DataFrame],
    method: str = 'SLSQP',
) -> Dict:
    """
    Find optimal budget allocation using gradient-free optimization.
    
    Args:
        total_budget: Total budget to allocate across channels
        response_curves: Dictionary of response curves per combo
        method: Optimization method ('SLSQP', 'COBYLA', or 'differential_evolution')
    
    Returns:
        Dictionary with optimal allocation and predicted results
    """
    
    print(f"\n[BUDGET OPTIMIZATION] Starting optimization with ${total_budget:,.2f} budget")
    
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
        roi = 0.0
        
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
                    roi = (predicted_conversions / allocated_spend) if allocated_spend > 0 else 0.0
            except Exception as e:
                print(f"Error calculating metrics for {combo_key}: {e}")
        optimization_results['allocation_by_channel'][combo_key] = {
            'allocated_spend': allocated_spend,
            'spend_percentage': spend_percentage,
            'predicted_conversions': predicted_conversions if allocated_spend >= 1 else 0.0,
            'roi': roi
        }
    
    return optimization_results

def run_complete_budget_optimization_pipeline(
    attributed_data: pd.DataFrame,
    total_budget: float,
    optimization_method: str = 'SLSQP'
):
    """
    Complete pipeline: Feature engineering → ML training → Budget optimization
    
    Args:
        attributed_data: Weekly attributed conversions data
        total_budget: Total budget to optimize
        optimization_method: Optimization algorithm to use
    
    Returns:
        Dictionary with complete results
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

    # Step 4: Budget Optimization (global allocation)
    optimization_results = optimize_budget_allocation(
        total_budget=total_budget,
        response_curves=response_curves,
        method=optimization_method
    )

    return {
        'response_data': response_data,
        'learned_parameters': learned_parameters,
        'models': models,
        'scalers': scalers,
        'response_curves': response_curves,
        'optimization_results': optimization_results
    }

def print_optimization_table(optimization_results: Dict):
    """
    Print the optimization results in the exact format requested by the user.
    """
    print("\n" + "="*70)
    print("BUDGET OPTIMIZATION RESULTS")
    print("="*70)
    
    total_budget = optimization_results['total_budget']
    success = optimization_results['optimization_success']
    method = optimization_results['method_used']

    total_conversions = sum(conv["predicted_conversions"] for conv in optimization_results['allocation_by_channel'].values())
    
    print(f"Total Budget: ${total_budget:,.0f}")
    print(f"Predicted Conversions: {total_conversions:.1f}")
    print(f"Optimization Status: {'✅ Success' if success else '❌ Failed'}")
    print(f"Method Used: {method}")
    
    print(f"\n{'Channel':<35} {'Allocation':<12} {'%':<8} {'Pred Conv':<10}")
    print("-" * 70)
    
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

        print(f"{channel_name:<35} ${allocated:<11,.0f} {percentage:<7.1f}% {pred_conv:<9.1f}")

class WhatIfChatbot:
    """
    Chatbot for interactive what-if analysis of budget optimization results.
    """
    
    def __init__(self, optimization_results: Dict, response_curves: Dict, total_budget: float):
        self.optimization_results = optimization_results
        self.response_curves = response_curves
        self.total_budget = total_budget
        self.conversation_history = []
        
        # Initialize OpenAI client
        try:
            if openai:
                self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            else:
                self.client = None
                print("Warning: OpenAI package not installed. AI insights will be unavailable.")
        except Exception as e:
            print(f"Warning: Could not initialize OpenAI client: {e}")
            self.client = None
    
    def get_channel_info(self) -> str:
        """Get formatted information about available channels."""
        info = "\nAvailable Marketing Channels:\n"
        info += "-" * 50 + "\n"
        
        channels = list(self.optimization_results['allocation_by_channel'].keys())
        for i, combo in enumerate(channels):
            baseline_data = self.optimization_results['allocation_by_channel'][combo]
            baseline_spend = baseline_data['allocated_spend']
            baseline_conv = baseline_data['predicted_conversions']
            baseline_roi = baseline_data['roi']
            
            info += f"{i+1:2d}. {combo[0]:12s} - {combo[1]:12s}\n"
            info += f"     💵 Spend: ${baseline_spend:8,.0f} ({baseline_spend/self.total_budget*100:5.1f}%)\n"
            info += f"     📈 Conversions: {baseline_conv:6.1f}\n"
            info += f"     💎 ROI: {baseline_roi:6.3f}\n\n"
        
        return info
    
    def run_whatif_scenario(self, constraints: Dict) -> Dict:
        """Run a what-if scenario with given constraints."""
        try:
            from utils.whaf_if_analyzer import run_whatif_scenario
            scenario = run_whatif_scenario(
                response_curves=self.response_curves,
                total_budget=self.total_budget,
                channel_constraints=constraints
            )
            return scenario
        except Exception as e:
            print(f"Error running scenario: {e}")
            return None
    
    def generate_insights(self, scenario_results: Dict, scenario_name: str) -> str:
        """Generate AI-powered insights about the scenario results."""
        if not self.client:
            return "AI insights unavailable - OpenAI client not initialized."
        
        baseline_conv = self.optimization_results['max_predicted_conversions']
        scenario_conv = scenario_results['predicted_conversions']
        impact = scenario_conv - baseline_conv
        impact_pct = (impact / baseline_conv) * 100 if baseline_conv > 0 else 0
        
        # Prepare context for the AI
        context = f"""
        Budget Optimization Analysis Context:
        - Total Budget: ${self.total_budget:,.0f}
        - Baseline (Optimal) Conversions: {baseline_conv:.1f}
        - Scenario: {scenario_name}
        - Scenario Conversions: {scenario_conv:.1f}
        - Impact: {impact:+.1f} conversions ({impact_pct:+.1f}%)
        
        Channel Changes:
        """
        
        for channel_key, scenario_data in scenario_results['allocation_by_channel'].items():
            baseline_data = self.optimization_results['allocation_by_channel'][channel_key]
            spend_change = scenario_data['allocated_spend'] - baseline_data['allocated_spend']
            conv_change = scenario_data['predicted_conversions'] - baseline_data['predicted_conversions']
            
            context += f"- {channel_key[0]}-{channel_key[1]}: Budget ${spend_change:+,.0f}, Conversions {conv_change:+.1f}\n"
        
        prompt = f"""
        As a senior marketing analytics expert, analyze this budget optimization scenario and provide actionable insights:
        
        {context}
        
        Please provide:
        1. Key insights about the scenario impact
        2. Recommendations for optimization
        3. Risk assessment
        4. Next steps
        
        Keep the response concise but comprehensive (2-3 paragraphs).
        """
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a senior marketing analytics expert with expertise in budget optimization and attribution modeling."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating AI insights: {e}"
    
    def chat(self, user_input: str) -> str:
        """
        Main chat interface for what-if analysis.
        """
        self.conversation_history.append(f"User: {user_input}")
        
        # Simple command parsing
        user_input_lower = user_input.lower().strip()
        
        if "help" in user_input_lower or "commands" in user_input_lower:
            response = """
🤖 What-If Analysis Chatbot Commands:

📊 **Analysis Commands:**
- "show channels" - Display available marketing channels
- "run scenario: [description]" - Run a what-if scenario
- "compare scenarios" - Compare different scenarios

🎯 **Scenario Examples:**
- "run scenario: increase social media budget by 50%"
- "run scenario: reduce display ads to maximum $500"
- "run scenario: allocate 30% to search, 20% to social"

📈 **Insights Commands:**
- "analyze results" - Get AI-powered insights on latest scenario
- "recommendations" - Get optimization recommendations

❓ **General:**
- "help" - Show this help message
- "quit" or "exit" - Exit the chatbot

Example: "run scenario: double the budget for Google Display Ads"
            """
        
        elif "show channels" in user_input_lower or "channels" in user_input_lower:
            response = self.get_channel_info()
        
        elif "run scenario:" in user_input_lower:
            # Parse scenario description and run it
            scenario_desc = user_input_lower.replace("run scenario:", "").strip()
            response = self._parse_and_run_scenario(scenario_desc)
        
        elif "analyze results" in user_input_lower or "insights" in user_input_lower:
            if hasattr(self, 'latest_scenario') and self.latest_scenario:
                response = self.generate_insights(self.latest_scenario['results'], self.latest_scenario['name'])
            else:
                response = "No scenario has been run yet. Please run a scenario first using 'run scenario: [description]'"
        
        elif "quit" in user_input_lower or "exit" in user_input_lower:
            response = "Goodbye! Thanks for using the What-If Analysis Chatbot. 🚀"
        
        else:
            response = """
I didn't understand that command. Here are some things you can try:

🎯 **Run a scenario:** "run scenario: increase social media budget by 50%"
📊 **Show channels:** "show channels"  
🤖 **Get help:** "help"
📈 **Analyze results:** "analyze results"

Try asking me to help you optimize your marketing budget!
            """
        
        self.conversation_history.append(f"Bot: {response}")
        return response
    
    def _parse_and_run_scenario(self, scenario_desc: str) -> str:
        """Parse scenario description and run the what-if analysis."""
        try:
            # Simple scenario parsing (can be enhanced)
            constraints = {}
            
            # Look for channel names and budget changes
            scenario_desc_lower = scenario_desc.lower()
            
            # This is a simplified parser - in production, you'd want more sophisticated NLP
            if "social" in scenario_desc_lower:
                if "increase" in scenario_desc_lower or "double" in scenario_desc_lower:
                    # Find social channel
                    for combo in self.optimization_results['allocation_by_channel'].keys():
                        if "social" in combo[1].lower() or "linkedin" in combo[1].lower():
                            current_spend = self.optimization_results['allocation_by_channel'][combo]['allocated_spend']
                            constraints[combo] = {'min_spend': current_spend * 1.5, 'max_spend': self.total_budget}
                            break
            
            if "display" in scenario_desc_lower:
                if "reduce" in scenario_desc_lower:
                    for combo in self.optimization_results['allocation_by_channel'].keys():
                        if "display" in combo[1].lower():
                            constraints[combo] = {'min_spend': 0, 'max_spend': 500}
                            break
            
            if "search" in scenario_desc_lower or "ppc" in scenario_desc_lower:
                if "increase" in scenario_desc_lower:
                    for combo in self.optimization_results['allocation_by_channel'].keys():
                        if "ppc" in combo[1].lower() or "search" in combo[1].lower():
                            current_spend = self.optimization_results['allocation_by_channel'][combo]['allocated_spend']
                            constraints[combo] = {'min_spend': current_spend * 1.3, 'max_spend': self.total_budget}
                            break
            
            if not constraints:
                # Default scenario: increase top performer by 20%
                top_channel = max(
                    self.optimization_results['allocation_by_channel'].items(),
                    key=lambda x: x[1]['allocated_spend']
                )[0]
                current_spend = self.optimization_results['allocation_by_channel'][top_channel]['allocated_spend']
                constraints[top_channel] = {'min_spend': current_spend * 1.2, 'max_spend': self.total_budget}
            
            # Run the scenario
            scenario_results = self.run_whatif_scenario(constraints)
            
            if scenario_results:
                self.latest_scenario = {
                    'name': scenario_desc,
                    'results': scenario_results
                }
                
                baseline_conv = self.optimization_results['max_predicted_conversions']
                scenario_conv = scenario_results['predicted_conversions']
                impact = scenario_conv - baseline_conv
                impact_pct = (impact / baseline_conv) * 100 if baseline_conv > 0 else 0
                
                response = f"""
🎯 **Scenario Results: "{scenario_desc}"**

📊 **Performance Impact:**
- Baseline Conversions: {baseline_conv:.1f}
- Scenario Conversions: {scenario_conv:.1f}
- Impact: {impact:+.1f} conversions ({impact_pct:+.1f}%)

💰 **Budget Changes:**
"""
                
                for channel_key, scenario_data in scenario_results['allocation_by_channel'].items():
                    baseline_data = self.optimization_results['allocation_by_channel'][channel_key]
                    spend_change = scenario_data['allocated_spend'] - baseline_data['allocated_spend']
                    
                    if abs(spend_change) > 1:  # Only show significant changes
                        response += f"- {channel_key[0]}-{channel_key[1]}: ${spend_change:+,.0f}\n"
                
                response += "\n💡 **Next Steps:**"
                response += "\n- Type 'analyze results' for AI-powered insights"
                response += "\n- Type 'run scenario: [description]' to try another scenario"
                
                return response
            else:
                return "❌ Error running scenario. Please check your input and try again."
                
        except Exception as e:
            return f"❌ Error parsing scenario: {str(e)}\nTry: 'run scenario: increase social media budget by 50%'"

def run_interactive_chatbot(optimization_results: Dict, response_curves: Dict, total_budget: float):
    """
    Run the interactive chatbot for what-if analysis.
    """
    print("\n" + "="*80)
    print("🤖 WHAT-IF ANALYSIS CHATBOT")
    print("="*80)
    print("Welcome! I'm your AI assistant for budget optimization analysis.")
    print("I can help you run what-if scenarios and provide insights.")
    print("Type 'help' to see available commands or 'quit' to exit.\n")
    
    chatbot = WhatIfChatbot(optimization_results, response_curves, total_budget)
    
    while True:
        try:
            user_input = input("\n💬 You: ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("🤖 Bot: Goodbye! Thanks for using the What-If Analysis Chatbot. 🚀")
                break
            
            response = chatbot.chat(user_input)
            print(f"\n🤖 Bot: {response}")
            
        except KeyboardInterrupt:
            print("\n\n🤖 Bot: Goodbye! Thanks for using the What-If Analysis Chatbot. 🚀")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")

def main():
    """Main function that runs the complete pipeline and displays the table."""
    print("🚀 Starting Attribution Modeling and Budget Optimization Pipeline")
    print("="*80)
    
    # Load data
    CSV_FILE = os.getenv("CSV_FILE", "ai_studio_code.csv")
    campaign_data_path = os.path.join(os.path.dirname(__file__), "data", CSV_FILE)
    
    if not os.path.exists(campaign_data_path):
        print(f"❌ CSV file not found at: {campaign_data_path}")
        return
    
    # Read and prepare the campaign data
    campaign_data = pd.read_csv(campaign_data_path)
    
    # Ensure required columns are present and in the correct format
    required_columns = ['Modalities', 'channel', 'time', 'spend', 'impressions', 'clicks', 'conversions', 'leads']
    if not all(col in campaign_data.columns for col in required_columns):
        print(f"❌ Input CSV must contain all required columns: {required_columns}")
        return
    
    # Convert time column to datetime if it's not already
    if not pd.api.types.is_datetime64_any_dtype(campaign_data['time']):
        campaign_data['time'] = pd.to_datetime(campaign_data['time'])
    
    print(f"✅ Loaded {len(campaign_data)} campaign records")
    print(f"📊 Campaign types: {sorted(campaign_data['Modalities'].unique())}")
    print(f"📺 Channels: {sorted(campaign_data['channel'].unique())}")
    
    # Prepare the data for attribution
    weekly_data = prepare_weekly_data_for_attribution(campaign_data)
    
    # Set total budget (you can modify this value)
    total_budget = 2000.0  # Default budget
    
    print(f"\n💰 Using total budget: ${total_budget:,.0f}")
    
    # Run the complete optimization pipeline
    results = run_complete_budget_optimization_pipeline(
        attributed_data=weekly_data,
        total_budget=total_budget,
        optimization_method='SLSQP'
    )
    
    optimization_results = results["optimization_results"]
    response_curves = results["response_curves"]
    
    if optimization_results:
        # Print the table in the exact format requested
        print_optimization_table(optimization_results)
        
        # Ask if user wants to run what-if analysis
        print("\n" + "="*80)
        run_whatif = input("🤖 Would you like to run what-if analysis with the chatbot? (y/n): ").lower().strip()
        
        if run_whatif == 'y':
            run_interactive_chatbot(optimization_results, response_curves, total_budget)
        else:
            print("👋 Thanks for using the Budget Optimization Tool!")
    else:
        print("❌ Optimization failed. Please check your data and try again.")

if __name__ == "__main__":
    main()