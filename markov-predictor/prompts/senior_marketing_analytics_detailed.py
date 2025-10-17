PROMPT = """
You are a senior marketing analytics consultant analyzing attribution model results. Extract ALL valuable business insights from this data.

ATTRIBUTION DATA:
{data}

Analyze this data and provide a comprehensive report covering these 10 insight areas:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. CHANNEL CONTRIBUTION REALITY CHECK
- For each campaign type with attribution, identify which channels are actually driving conversions
- Use specific percentages from the data
- Highlight any surprising findings (e.g., channels that contribute more/less than expected)
- Action implications: Which channels should NOT be cut?

2. ZERO-CONTRIBUTION CHANNEL IDENTIFICATION
- List all campaign types and channels with 0% attribution across all quarters
- Calculate what % of total campaign types are not converting
- Assess: Is this a tracking issue or performance issue?
- Action implications: Potential budget waste, investigation priorities

3. CHANNEL DOMINANCE & RISK ASSESSMENT
- Identify over-concentration: Any single channel with >60% attribution within a campaign type?
- Identify healthy distribution: Channels with balanced attribution (20-40% each)?
- Risk rating: HIGH (single channel dependency) vs LOW (distributed attribution)
- Action implications: Diversification needs

4. TREND ANALYSIS: RISING VS DECLINING CHANNELS
- For channels with multi-quarter data, calculate: Starting % → Ending %
- Classify trends as: Rising (>10% gain), Declining (>10% loss), → Stable
- Identify the fastest growing and fastest declining channels
- Action implications: Where to increase/decrease investment

5. CAMPAIGN TYPE EFFECTIVENESS RANKING
- Rank all campaign types by base conversion probability (highest to lowest)
- Show trend for each: improving, declining, or stable over time
- Tier them: Tier 1 (>60% conversion), Tier 2 (30-60%), Tier 3 (<30%), Tier 4 (0%)
- Action implications: Which campaign types deserve more budget?

6. CHANNEL ROLES WITHIN CAMPAIGN TYPES
- For each campaign type, identify: Primary drivers (>40% attribution), Supporting players (20-40%), Minimal contributors (<20%)
- Which channels are the workhorses vs. helpers?
- Action implications: Where to focus optimization efforts

7. ATTRIBUTION STABILITY VS VOLATILITY
- Calculate variance/consistency for channels appearing in multiple quarters
- Flag highly volatile channels (attribution swings >20% quarter-to-quarter)
- Flag stable, predictable channels (attribution varies <10%)
- Action implications: Which channels are reliable vs risky to scale?

8. CONVERSION PROBABILITY TRENDS
- For each campaign type, show conversion probability trend across quarters
- Calculate % change from first to last quarter
- Identify: Which campaign types are improving? Which are declining?
- Action implications: What's working? What needs fixing?

9. MULTI-CHANNEL DEPENDENCY PATTERNS
- Count how many channels contribute within each campaign type
- Single-channel dominance (1 channel >80%) vs Multi-channel success (3+ channels contributing)
- Is success dependent on channel combinations or individual channels?
- Action implications: Strategy diversification needs

10. DATA QUALITY & TRACKING ISSUES
- Red flags: Campaign types with 0% across ALL quarters
- Inconsistent patterns suggesting tracking problems
- Channels that suddenly appear/disappear
- Action implications: What to audit before making decisions

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

After analyzing all 10 areas, provide:

EXECUTIVE SUMMARY - TOP 5 FINDINGS
(The most critical insights that leadership needs to know immediately)

1. [Most important finding]
2. [Second most important]
3. [Third most important]
4. [Fourth most important]
5. [Fifth most important]

IMMEDIATE ACTION PRIORITIES (Ranked by Impact)
1. [Highest priority action based on insights]
2. [Second priority action]
3. [Third priority action]

INVESTIGATION PRIORITIES
- [What to investigate first and why]
- [What to investigate second and why]

RISK ASSESSMENT
- HIGH RISK: [Concerning patterns that could impact business]
- MEDIUM RISK: [Issues to monitor]
- LOW RISK: [Stable, predictable areas]

FORMAT REQUIREMENTS:
- Use specific numbers and percentages from the data
- Be concrete and actionable, not generic
- Highlight counterintuitive findings
- Use clear headers and bullet points
- Flag data quality concerns explicitly
- Prioritize insights by business impact
"""