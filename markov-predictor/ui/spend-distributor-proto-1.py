import os
import pandas as pd
import streamlit as st

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.preperator import prepare_weekly_data_for_attribution
from utils.pipeline import run_complete_budget_optimization_pipeline



# --------------------------
# Streamlit Page Setup
# --------------------------
st.set_page_config(
    page_title="📊 Marketing Budget Optimizer",
    page_icon="💰",
    layout="wide"
)

st.title("📈 Marketing Budget Optimization Dashboard")
st.markdown(
    """
    Optimize your marketing spend across campaigns and channels using data-driven insights.  
    Upload or use the sample dataset, set your **total budget**, and choose your **target period** to run optimization.
    """
)

# --------------------------
# Load Campaign Data
# --------------------------
@st.cache_data
def load_campaign_data():
    campaign_data_path = os.path.join("data", "pfizer-data.csv")
    df = pd.read_csv(campaign_data_path)
    if not pd.api.types.is_datetime64_any_dtype(df['time']):
        df['time'] = pd.to_datetime(df['time'])
    return df

campaign_data = load_campaign_data()

st.sidebar.header("⚙️ Input Parameters")

# --------------------------
# Sidebar Inputs
# --------------------------
# Month name mapping
month_names = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December"
}

total_budget = st.sidebar.number_input("💵 Total Budget", min_value=1000.0, value=50000.0, step=1000.0, format="%.2f")

target_month_name = st.sidebar.selectbox("📅 Target Month", list(month_names.values()), index=5)
target_month = [k for k, v in month_names.items() if v == target_month_name][0]

target_quarter_month = st.sidebar.slider("🗓️ Target Quarter Month", min_value=1, max_value=3, value=1)
target_week_of_quarter = st.sidebar.slider("📆 Target Week of Quarter", min_value=1, max_value=13, value=2)

# --------------------------
# Prepare Data
# --------------------------
st.subheader("🔍 Campaign Overview")
st.dataframe(
    campaign_data.head(10),
    use_container_width=True,
    hide_index=True
)

# --------------------------
# Run Optimization
# --------------------------
if st.sidebar.button("🚀 Run Optimization"):
    with st.spinner("Running optimization pipeline... Please wait ⏳"):
        weekly_data = prepare_weekly_data_for_attribution(campaign_data)
        
        optimization_results_and_insights, _ = run_complete_budget_optimization_pipeline(
            attributed_data=weekly_data,
            total_budget=total_budget,
            target_month=target_month,
            target_quarter_month=target_quarter_month,
            target_week_of_quarter=target_week_of_quarter,
            optimization_method='SLSQP'
        )

    optimization_results = optimization_results_and_insights.get("optimization_results", None)
    if optimization_results:
        allocation = optimization_results["allocation_by_channel"]

        optimization_df = pd.DataFrame([
            {
                "Campaign Type": combo[0],
                "Channel": combo[1],
                "Allocated Spend ($)": round(data["allocated_spend"], 2),
                "Spend %": round(data["spend_percentage"] * 100, 2),
                "Predicted Conversions": round(data["predicted_conversions"], 2),
                "ROI": round(data["roi"], 2),
            }
            for combo, data in allocation.items()
        ])

        # Save CSV
        csv_path = "optimal_budget_allocation.csv"
        optimization_df.to_csv(csv_path, index=False)

        st.success(f"✅ Optimization complete for **{target_month_name}**. Results saved to `{csv_path}`.")
        st.markdown("### 📊 Optimal Budget Allocation Results")
        st.dataframe(optimization_df, use_container_width=True, hide_index=True)

        # Download button
        st.download_button(
            label="📥 Download Results as CSV",
            data=optimization_df.to_csv(index=False).encode('utf-8'),
            file_name="optimal_budget_allocation.csv",
            mime="text/csv"
        )

    else:
        st.error("❌ Optimization failed. Please check your input data or configuration.")

else:
    st.info("💡 Set your parameters in the sidebar and click **Run Optimization** to begin.")

# --------------------------
# Footer
# --------------------------
st.markdown("---")
