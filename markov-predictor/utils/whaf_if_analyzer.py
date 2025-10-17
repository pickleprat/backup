"""
What-If Analysis Module for Budget Optimization
Add these functions to your existing code to enable scenario analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns

def run_whatif_scenario(
    response_curves: Dict[Tuple, pd.DataFrame],
    total_budget: float,
    channel_constraints: Dict[Tuple[str, str], Dict[str, float]],
    # target_month: int = 6,
    # target_quarter_month: int = 1,
    # target_week_of_quarter: int = 2,
) -> Dict:
    """
    Run a what-if scenario with specific channel investment constraints.
    
    Args:
        response_curves: Pre-computed response curves for all channels
        total_budget: Total budget to allocate
        channel_constraints: Dict mapping (Modalities, channel) to constraints
            Example: {
                ('Brand', 'Social'): {'min_spend': 5000, 'max_spend': 10000},
                ('Performance', 'Search'): {'min_spend': 8000, 'max_spend': 15000}
            }
        target_month: Target month for optimization
        target_quarter_month: Month within quarter
        target_week_of_quarter: Week within quarter
    
    Returns:
        Dictionary with scenario results and comparison to unconstrained optimal
    """
    
    print(f"\n[WHAT-IF SCENARIO] Running constrained optimization")
    print(f"[WHAT-IF SCENARIO] Total Budget: ${total_budget:,.2f}")
    print(f"[WHAT-IF SCENARIO] Channel Constraints: {len(channel_constraints)}")
    
    for combo, constraints in channel_constraints.items():
        print(f"  - {combo[0]}-{combo[1]}: ${constraints.get('min_spend', 0):,.0f} - ${constraints.get('max_spend', total_budget):,.0f}")
    
    channel_combos = list(response_curves.keys())
    n_channels = len(channel_combos)
    
    # Create objective function
    def objective_function(spend_allocation_vector):
        total_conversions = 0
        for i, combo_key in enumerate(channel_combos):
            allocated_spend = spend_allocation_vector[i]
            if allocated_spend <= 0:
                continue
            
            curve = response_curves[combo_key]
            predicted_conversions = np.interp(
                allocated_spend,
                curve['spend'],
                curve['predicted_conversions']
            )
            total_conversions += predicted_conversions
        
        return -total_conversions
    
    # Budget constraint
    def budget_constraint(spend_vector):
        return total_budget - sum(spend_vector)
    
    # Build bounds with channel constraints
    bounds = []
    for combo_key in channel_combos:
        if combo_key in channel_constraints:
            min_spend = channel_constraints[combo_key].get('min_spend', 0)
            max_spend = channel_constraints[combo_key].get('max_spend', total_budget)
            # Ensure bounds respect curve limits
            curve = response_curves[combo_key]
            curve_max = float(curve['spend'].max())
            max_spend = min(max_spend, curve_max)
            bounds.append((min_spend, max_spend))
        else:
            # Unconstrained channels - use curve limits
            curve = response_curves[combo_key]
            bounds.append((0.0, float(curve['spend'].max())))
    
    # Initial guess respecting constraints
    initial_guess = []
    remaining_budget = total_budget
    
    # First allocate minimum required amounts
    for i, combo_key in enumerate(channel_combos):
        if combo_key in channel_constraints:
            min_spend = channel_constraints[combo_key].get('min_spend', 0)
            initial_guess.append(min_spend)
            remaining_budget -= min_spend
        else:
            initial_guess.append(0.0)
    
    # Distribute remaining budget proportionally
    unconstrained_channels = [i for i, ck in enumerate(channel_combos) if ck not in channel_constraints]
    if unconstrained_channels and remaining_budget > 0:
        per_channel = remaining_budget / len(unconstrained_channels)
        for i in unconstrained_channels:
            initial_guess[i] = per_channel
    
    # Optimize with constraints
    from scipy.optimize import minimize
    
    constraints = [{'type': 'eq', 'fun': budget_constraint}]
    
    result = minimize(
        objective_function,
        initial_guess,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )
    
    if not result.success:
        print(f"[WHAT-IF SCENARIO] Optimization warning: {result.message}")
    
    optimal_allocation = result.x
    max_conversions = -result.fun
    
    print(f"[WHAT-IF SCENARIO] Scenario Result: {max_conversions:.2f} total predicted conversions")
    
    # Build results
    scenario_results = {
        'total_budget': total_budget,
        'constraints_applied': channel_constraints,
        'predicted_conversions': max_conversions,
        'optimization_success': result.success,
        'allocation_by_channel': {}
    }
    
    for i, combo_key in enumerate(channel_combos):
        allocated_spend = optimal_allocation[i]
        curve = response_curves[combo_key]
        predicted_conversions = float(np.interp(
            allocated_spend,
            curve['spend'],
            curve['predicted_conversions']
        ))
        
        scenario_results['allocation_by_channel'][combo_key] = {
            'allocated_spend': allocated_spend,
            'spend_percentage': (allocated_spend / total_budget) * 100,
            'predicted_conversions': predicted_conversions,
            'roi': predicted_conversions / allocated_spend if allocated_spend > 0 else 0,
            'constrained': combo_key in channel_constraints
        }
    
    return scenario_results


def compare_scenarios(
    baseline_results: Dict,
    scenario_results: List[Dict],
    scenario_names: List[str]
) -> pd.DataFrame:
    """
    Compare multiple what-if scenarios against baseline.
    
    Args:
        baseline_results: Results from unconstrained optimization
        scenario_results: List of scenario result dictionaries
        scenario_names: Names for each scenario
    
    Returns:
        DataFrame with comparison metrics
    """
    
    comparison_data = []
    
    # Add baseline
    baseline_conv = baseline_results['max_predicted_conversions']
    comparison_data.append({
        'scenario': 'Baseline (Optimal)',
        'total_conversions': baseline_conv,
        'conversion_change': 0,
        'conversion_change_pct': 0.0
    })
    
    # Add each scenario
    for scenario, name in zip(scenario_results, scenario_names):
        scenario_conv = scenario['predicted_conversions']
        change = scenario_conv - baseline_conv
        change_pct = (change / baseline_conv) * 100 if baseline_conv > 0 else 0
        
        comparison_data.append({
            'scenario': name,
            'total_conversions': scenario_conv,
            'conversion_change': change,
            'conversion_change_pct': change_pct
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    print("\n" + "="*70)
    print("SCENARIO COMPARISON")
    print("="*70)
    print(comparison_df.to_string(index=False))
    
    return comparison_df


def analyze_channel_tradeoffs(
    response_curves: Dict[Tuple, pd.DataFrame],
    total_budget: float,
    channel_to_increase: Tuple[str, str],
    increase_amounts: List[float]
) -> pd.DataFrame:
    """
    Analyze tradeoffs when forcing increased investment in a specific channel.
    
    Args:
        response_curves: Pre-computed response curves
        total_budget: Total budget
        channel_to_increase: (Modalities, channel) tuple for channel to increase
        increase_amounts: List of absolute spend amounts to test for the channel
    
    Returns:
        DataFrame with tradeoff analysis
    """
    
    print(f"\n[TRADEOFF ANALYSIS] Analyzing investment increases in {channel_to_increase[0]}-{channel_to_increase[1]}")
    
    tradeoff_results = []
    
    for increase_amount in increase_amounts:
        # Run constrained optimization
        constraints = {
            channel_to_increase: {
                'min_spend': increase_amount,
                'max_spend': increase_amount  # Force exact allocation
            }
        }
        
        scenario = run_whatif_scenario(
            response_curves=response_curves,
            total_budget=total_budget,
            channel_constraints=constraints
        )
        
        # Calculate impact on target channel
        target_data = scenario['allocation_by_channel'][channel_to_increase]
        
        tradeoff_results.append({
            f'{channel_to_increase[0]}-{channel_to_increase[1]}_spend': increase_amount,
            'total_conversions': scenario['predicted_conversions'],
            'target_channel_conversions': target_data['predicted_conversions'],
            'target_channel_roi': target_data['roi']
        })
    
    tradeoff_df = pd.DataFrame(tradeoff_results)
    
    print("\n" + "="*70)
    print(f"TRADEOFF ANALYSIS: {channel_to_increase[0]}-{channel_to_increase[1]}")
    print("="*70)
    print(tradeoff_df.to_string(index=False))
    
    return tradeoff_df


def visualize_whatif_scenarios(
    baseline_results: Dict,
    scenario_results: List[Dict],
    scenario_names: List[str],
    save_path: Optional[str] = None
):
    """
    Visualize comparison between baseline and what-if scenarios.
    """
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Total conversions comparison
    ax1 = axes[0, 0]
    scenarios = ['Baseline'] + scenario_names
    conversions = [baseline_results['max_predicted_conversions']] + \
                  [s['predicted_conversions'] for s in scenario_results]
    
    colors = ['green'] + ['orange'] * len(scenario_names)
    bars = ax1.bar(scenarios, conversions, color=colors, alpha=0.7)
    ax1.set_ylabel('Total Conversions')
    ax1.set_title('Total Conversions by Scenario')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}',
                ha='center', va='bottom')
    
    # 2. Channel allocation comparison (stacked bar)
    ax2 = axes[0, 1]
    
    all_channels = list(baseline_results['allocation_by_channel'].keys())
    channel_labels = [f"{c[0]}-{c[1]}" for c in all_channels]
    
    baseline_allocations = [baseline_results['allocation_by_channel'][c]['allocated_spend'] 
                           for c in all_channels]
    
    x = np.arange(len(scenarios))
    width = 0.6
    
    # Stack baseline
    bottom = np.zeros(len(scenarios))
    for i, channel in enumerate(all_channels):
        heights = [baseline_results['allocation_by_channel'][channel]['allocated_spend']]
        for scenario in scenario_results:
            heights.append(scenario['allocation_by_channel'][channel]['allocated_spend'])
        
        ax2.bar(x, heights, width, label=channel_labels[i], bottom=bottom)
        bottom += heights
    
    ax2.set_ylabel('Allocated Spend ($)')
    ax2.set_title('Budget Allocation by Channel')
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=45)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 3. ROI comparison
    ax3 = axes[1, 0]
    
    for scenario_idx, (scenario_name, scenario) in enumerate(zip(['Baseline'] + scenario_names, 
                                                                  [baseline_results] + scenario_results)):
        alloc = scenario['allocation_by_channel'] if 'allocation_by_channel' in scenario else \
                baseline_results['allocation_by_channel']
        
        channels = list(alloc.keys())
        rois = [alloc[c]['roi'] for c in channels]
        
        x_pos = np.arange(len(channels)) + scenario_idx * 0.2
        ax3.bar(x_pos, rois, width=0.15, label=scenario_name, alpha=0.7)
    
    ax3.set_ylabel('ROI')
    ax3.set_title('ROI by Channel and Scenario')
    ax3.set_xticks(np.arange(len(channels)) + 0.2)
    ax3.set_xticklabels(channel_labels, rotation=45)
    ax3.legend()
    
    # 4. Conversion loss analysis
    ax4 = axes[1, 1]
    
    baseline_conv = baseline_results['max_predicted_conversions']
    conv_changes = [0] + [(s['predicted_conversions'] - baseline_conv) / baseline_conv * 100 
                          for s in scenario_results]
    
    colors_change = ['green' if x >= 0 else 'red' for x in conv_changes]
    bars = ax4.bar(scenarios, conv_changes, color=colors_change, alpha=0.7)
    ax4.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
    ax4.set_ylabel('% Change in Conversions')
    ax4.set_title('Conversion Impact vs Baseline')
    ax4.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom' if height >= 0 else 'top')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n📊 Saved scenario visualization to '{save_path}'")
    
    plt.show()


# ================== EXAMPLE USAGE ==================

# def example_whatif_analysis():
#     """
#     Example showing how to use the what-if analysis functions.
    
#     Add this to your main_complete_pipeline() function after optimization.
#     """
    
#     # Assume you have these from the main pipeline:
#     # - response_curves
#     # - optimization_results (baseline)
#     # - total_budget
    
#     print("\n" + "="*70)
#     print("WHAT-IF SCENARIO ANALYSIS")
#     print("="*70)
    
#     # Scenario 1: Increase Social spend by 50%
#     baseline_social_spend = optimization_results['allocation_by_channel'][('Brand', 'Social')]['allocated_spend']
    
#     scenario1 = run_whatif_scenario(
#         response_curves=response_curves,
#         total_budget=total_budget,
#         channel_constraints={
#             ('Brand', 'Social'): {
#                 'min_spend': baseline_social_spend * 1.5,
#                 'max_spend': baseline_social_spend * 1.5
#             }
#         }
#     )
    
#     # Scenario 2: Increase Search spend, decrease Display
#     scenario2 = run_whatif_scenario(
#         response_curves=response_curves,
#         total_budget=total_budget,
#         channel_constraints={
#             ('Performance', 'Search'): {
#                 'min_spend': 15000,
#                 'max_spend': 15000
#             },
#             ('Performance', 'Display'): {
#                 'min_spend': 0,
#                 'max_spend': 5000
#             }
#         }
#     )
    
#     # Compare scenarios
#     comparison = compare_scenarios(
#         baseline_results=optimization_results,
#         scenario_results=[scenario1, scenario2],
#         scenario_names=['50% More Social', 'Search Focus']
#     )
    
#     # Analyze tradeoffs
#     tradeoff_analysis = analyze_channel_tradeoffs(
#         response_curves=response_curves,
#         total_budget=total_budget,
#         channel_to_increase=('Brand', 'Social'),
#         increase_amounts=[5000, 7500, 10000, 12500, 15000]
#     )
    
#     # Visualize
#     visualize_whatif_scenarios(
#         baseline_results=optimization_results,
#         scenario_results=[scenario1, scenario2],
#         scenario_names=['50% More Social', 'Search Focus'],
#         save_path='whatif_scenario_comparison.png'
#     )
    
#     return {
#         'scenarios': [scenario1, scenario2],
#         'comparison': comparison,
#         'tradeoff_analysis': tradeoff_analysis
#     }