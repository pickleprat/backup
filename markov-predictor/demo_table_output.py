"""
Demo script to show the expected table output format.
This simulates what the attribution-modelling-v4.py will produce.
"""

def print_optimization_table_demo():
    """
    Print the optimization results in the exact format requested by the user.
    This is a demo showing the expected output format.
    """
    print("\n" + "="*70)
    print("BUDGET OPTIMIZATION RESULTS")
    print("="*70)
    
    total_budget = 2000.0
    total_conversions = 120000.0
    
    print(f"Total Budget: ${total_budget:,.0f}")
    print(f"Predicted Conversions: {total_conversions:.1f}")
    print(f"Optimization Status: ✅ Success")
    print(f"Method Used: SLSQP")
    
    print(f"\n{'Channel':<35} {'Allocation':<12} {'%':<8} {'Pred Conv':<10}")
    print("-" * 70)
    
    # Sample data matching the user's expected output
    sample_data = [
        ("Small Molecule-Google Display Ads", 245, 12.2, 16013.3),
        ("Large Molecule-PPC Ads", 245, 12.2, 9428.9),
        ("Oral Solid Dose-Google Display Ads", 245, 12.2, 9879.2),
        ("Sterile Injectables-Linkedin Ads", 245, 12.2, 18213.3),
        ("Sterile Injectables-Linkedin Organic", 163, 8.2, 8811.4),
        ("API-PPC Ads", 122, 6.1, 12100.9),
        ("mAbs-PPC Ads", 122, 6.1, 10502.9),
        ("Sterile Injectables-Google Display Ads", 122, 6.1, 13978.8),
        ("mAbs-Linkedin Ads", 122, 6.1, 16589.5),
        ("Oral Solid Dose-Media Buy", 122, 6.1, 19655.4),
        ("CDMO-Media Buy", 122, 6.1, 9433.6),
        ("API-Google Display Ads", 122, 6.1, 14099.9),
        ("Sterile Injectables-PPC Ads", 0, 0.0, 0.0),
        ("Oral Solid Dose-PPC Ads", 0, 0.0, 0.0),
        ("mAbs-Linkedin Organic", 0, 0.0, 0.0),
        ("API-Media Buy", 0, 0.0, 0.0),
        ("mAbs-Media Buy", 0, 0.0, 0.0),
        ("Oral Solid Dose-Linkedin Organic", 0, 0.0, 0.0),
        ("Large Molecule-Linkedin Organic", 0, 0.0, 0.0),
        ("CDMO-Google Display Ads", 0, 0.0, 0.0),
        ("mAbs-Google Display Ads", 0, 0.0, 0.0),
        ("Sterile Injectables-Media Buy", 0, 0.0, 0.0),
        ("Small Molecule-PPC Ads", 0, 0.0, 0.0),
        ("API-Linkedin Ads", 0, 0.0, 0.0),
        ("Small Molecule-Media Buy", 0, 0.0, 0.0),
        ("Large Molecule-Linkedin Ads", 0, 0.0, 0.0),
        ("Large Molecule-Media Buy", 0, 0.0, 0.0),
        ("API-Linkedin Organic", 0, 0.0, 0.0),
        ("CDMO-Linkedin Ads", 0, 0.0, 0.0),
        ("Oral Solid Dose-Linkedin Ads", 0, 0.0, 0.0),
        ("Small Molecule-Linkedin Ads", 0, 0.0, 0.0),
        ("CDMO-Linkedin Organic", 0, 0.0, 0.0),
        ("CDMO-PPC Ads", 0, 0.0, 0.0),
        ("Large Molecule-Google Display Ads", 0, 0.0, 0.0),
        ("Small Molecule-Linkedin Organic", 0, 0.0, 0.0),
    ]
    
    for channel_name, allocation, percentage, pred_conv in sample_data:
        print(f"{channel_name:<35} ${allocation:<11,.0f} {percentage:<7.1f}% {pred_conv:<9.1f}")

def demo_chatbot_interface():
    """
    Demo the chatbot interface functionality.
    """
    print("\n" + "="*80)
    print("🤖 WHAT-IF ANALYSIS CHATBOT DEMO")
    print("="*80)
    print("Welcome! I'm your AI assistant for budget optimization analysis.")
    print("I can help you run what-if scenarios and provide insights.")
    print("Type 'help' to see available commands or 'quit' to exit.\n")
    
    print("📊 **Example Commands:**")
    print("- 'show channels' - Display available marketing channels")
    print("- 'run scenario: increase social media budget by 50%' - Run a what-if scenario")
    print("- 'analyze results' - Get AI-powered insights on latest scenario")
    print("- 'help' - Show all available commands")
    print("- 'quit' - Exit the chatbot")
    
    print("\n🎯 **Example Scenario Results:**")
    print("""
🎯 **Scenario Results: "increase social media budget by 50%"**

📊 **Performance Impact:**
- Baseline Conversions: 120000.0
- Scenario Conversions: 125000.0
- Impact: +5000.0 conversions (+4.2%)

💰 **Budget Changes:**
- Small Molecule-Google Display Ads: +$100
- Large Molecule-PPC Ads: -$50

💡 **Next Steps:**
- Type 'analyze results' for AI-powered insights
- Type 'run scenario: [description]' to try another scenario
    """)

if __name__ == "__main__":
    print("🚀 Attribution Modeling v4 - Demo Output")
    print("="*80)
    
    # Show the table output
    print_optimization_table_demo()
    
    # Show chatbot demo
    demo_chatbot_interface()
    
    print("\n" + "="*80)
    print("✅ This is the expected output format from attribution-modelling-v4.py")
    print("The actual implementation will use real optimization results from your data.")
    print("="*80)
