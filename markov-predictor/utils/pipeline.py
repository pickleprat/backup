import pandas as pd 
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import numpy as np 
from scipy.optimize import minimize, differential_evolution

def generate_response_curves(
    models: dict, 
    scalers: dict, 
    learned_parameters: dict,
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

def generate_all_response_curves(
    models: dict, 
    scalers: dict, 
    learned_parameters: dict,
    total_budget: float = None,
    n_points: int = 50
) -> dict[tuple, pd.DataFrame]:
    """
    Generate and store response curves for all channel combinations.
    Now starts from $0 and uses dynamic maximum based on total budget.
    """
    all_curves = {}
    print("Models: ", models)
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

def fit_ML_per_combo(response_ready_data: pd.DataFrame): # change the features u are sending to the ML model since u are giving it only spend and time features. And that is making the ML model learning rely heavily on time instead of spend variables and thus the response curves are wavy instead of S shaped had the model relied more on the spend variable.
    """
    OPTION A: Fit separate ML model per (Modalities, channel) combo.
    Best for B2B with distinct channel behaviors.
    
    Input: Output from prepare_response_curve_data() with adstocked/saturated spend
    Output: dictionary of trained models per combo
    """
    models = {}
    scalers = {}

    print("Response ready data: ", response_ready_data.groupby(["Modalities", "channel"]))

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
        y = group_copy['clicks']  # Target: clicks 
        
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
        
        print(f"Trained model for {Modalities}-{channel}: R² = {model.score(X_scaled, y):.3f}")
    
    return models, scalers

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

def generate_budget_optimization_insights(response_curves, learned_parameters):
    """
    Generate actionable budget optimization insights from response curves.
    
    Input: response_curves dict and learned_parameters dict
    Output: dictionary with optimization recommendations per combo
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
            optimal_roi = curve_clean.loc[max_marginal_idx, 'roi']
            
            # Calculate efficiency metrics
            current_spend = curve_clean['spend'].median()  # Assume current spend is median
            current_conversions = curve_clean.loc[curve_clean['spend'].sub(current_spend).abs().idxmin(), 'predicted_conversions']
            
            spend_efficiency = optimal_conversions / optimal_spend if optimal_spend > 0 else 0
            improvement_potential = (optimal_conversions - current_conversions) / current_conversions if current_conversions > 0 else 0
            
            insights[(Modalities, channel)] = {
                'optimal_spend': optimal_spend,
                'optimal_conversions': optimal_conversions,
                'optimal_roi': optimal_roi,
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
            print(f"   ROI: {optimal_roi:.2f}")
            print(f"   Improvement Potential: {improvement_potential*100:.1f}%")
            print(f"   Recommendation: {insights[(Modalities, channel)]['recommendation'].upper()}")
    
    return insights

def optimize_budget_allocation(
    total_budget: float,
    response_curves: dict[tuple, pd.DataFrame],
    target_month: int = 6,
    target_quarter_month: int = 1,
    target_week_of_quarter: int = 2,
    method: str = 'SLSQP',
) -> dict:
    """
    Find optimal budget allocation using gradient-free optimization.
    
    Args:
        total_budget: Total budget to allocate across channels
        models: dictionary of trained ML models per combo
        scalers: dictionary of feature scalers per combo
        learned_parameters: dictionary of media parameters per combo
        target_month: Target month for optimization (1-12)
        target_quarter_month: Month within quarter (0-2)
        target_week_of_quarter: Week within quarter (0-12)
        method: Optimization method ('SLSQP', 'COBYLA', or 'differential_evolution')
        bounds_multiplier: Maximum spend per channel as multiple of equal allocation
    
    Returns:
        dictionary with optimal allocation and predicted results
    """
    
    print(f"\n[BUDGET OPTIMIZATION] Starting optimization with ${total_budget:,.2f} budget")
    print(f"[BUDGET OPTIMIZATION] Target period: Month {target_month}, Quarter Month {target_quarter_month}, Week {target_week_of_quarter}")
    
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
            maxiter=200,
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
            options={'maxiter': 1000}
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
            'predicted_conversions': predicted_conversions,
            'roi': roi
        }
    
    return optimization_results


def analyze_optimization_results(optimization_results: dict, current_allocation: dict = None) -> dict:
    """
    Analyze and display optimization results with actionable insights.
    
    Args:
        optimization_results: Output from optimize_budget_allocation()
        current_allocation: Optional current spend allocation for comparison
    
    Returns:
        dictionary with analysis insights
    """
    
    print("\n" + "="*70)
    print("BUDGET OPTIMIZATION RESULTS")
    print("="*70)
    
    total_budget = optimization_results['total_budget']
    max_conversions = optimization_results['max_predicted_conversions']
    success = optimization_results['optimization_success']
    method = optimization_results['method_used']
    
    print(f"Total Budget: ${total_budget:,.0f}")
    print(f"Predicted Conversions: {max_conversions:.1f}")
    print(f"Optimization Status: {'✅ Success' if success else '❌ Failed'}")
    print(f"Method Used: {method}")
    
    print(f"\n{'Channel':<25} {'Allocation':<12} {'%':<8} {'Pred Conv':<10} {'ROI':<8}")
    print("-" * 70)
    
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
        roi = data['roi']
        
        print(f"{channel_name:<25} ${allocated:<11,.0f} {percentage:<7.1f}% {pred_conv:<9.1f} {roi:<7.2f}")
        
        # Generate insights
        if percentage > 30:
            insights.append(f"🎯 {channel_name}: High allocation ({percentage:.1f}%) - Primary driver")
        elif percentage < 5 and allocated > 0:
            insights.append(f"⚠️  {channel_name}: Low allocation ({percentage:.1f}%) - Consider reallocation")
        
        if roi > 0.5:
            insights.append(f"💰 {channel_name}: High ROI ({roi:.2f}) - Efficient channel")
        elif roi < 0.1 and allocated > 0:
            insights.append(f"📉 {channel_name}: Low ROI ({roi:.2f}) - Review performance")
    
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
    target_month: int = 6,
    target_quarter_month: int = 1,
    target_week_of_quarter: int = 2,
    optimization_method: str = 'SLSQP'
) -> tuple[dict, dict]:
    """
    Complete pipeline: Feature engineering → ML training → Budget optimization
    
    Args:
        attributed_data: Weekly attributed conversions data
        total_budget: Total budget to optimize
        target_month: Target month for optimization (1-12)
        target_quarter_month: Month within quarter (0-2)
        target_week_of_quarter: Week within quarter (0-12)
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
    print(f"   Trained {len(models)} ML models")

    # Step 3: Generate response curves per combo (unified step)
    print("\n3️⃣ Generating response curves per combo...")
    response_curves = generate_all_response_curves(models, scalers, learned_parameters)

    print(response_curves)

    # Step 4: Curve-based insights (per-combo recommendations)
    print("\n4️⃣ Generating curve-based insights...")
    curve_insights = generate_budget_optimization_insights(response_curves, learned_parameters)

    # Step 5: Budget Optimization (global allocation)
    print(f"\n5️⃣ Optimizing Budget Allocation (${total_budget:,.0f})...")
    print(f"   Target Period: Month {target_month}, Quarter Month {target_quarter_month}, Week {target_week_of_quarter}")
    optimization_results = optimize_budget_allocation(
        total_budget=total_budget,
        response_curves=response_curves,
        target_month=target_month,
        target_quarter_month=target_quarter_month,
        target_week_of_quarter=target_week_of_quarter,
        method=optimization_method
    )

    # Step 6: Optimization analysis
    print("\n6️⃣ Analyzing optimization results...")
    optimization_analysis = analyze_optimization_results(optimization_results)

    # Unified return
    return {
        'response_data': response_data,
        'learned_parameters': learned_parameters,
        'models': models,
        'scalers': scalers,
        'response_curves': response_curves,
        'curve_insights': curve_insights,
        'optimization_results': optimization_results,
        'optimization_analysis': optimization_analysis
    }, optimization_analysis
