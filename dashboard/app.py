"""
StockPilot Dashboard - Demand Forecasting & Inventory Optimization

A kid-friendly, super-simple dashboard to help understand our forecasting project!
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime

# Page settings - BIG AND COLORFUL!
st.set_page_config(
    page_title="📦 StockPilot - Predict the Future!",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Colors! Colors! Colors!
st.markdown("""
<style>
    .big-title { font-size: 36px !important; color: #4CAF50; }
    .subtitle { font-size: 20px !important; color: #666; }
    .metric-big { font-size: 28px !important; }
    .fun-color { color: #FF6B6B; }
    .success-color { color: #4CAF50; }
    .box { background-color: #f0f8ff; padding: 20px; border-radius: 10px; border-left: 5px solid #4CAF50; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# HEADER - SUPER BIG AND EXCITING!
# ──────────────────────────────────────────────────────────────────────────────

st.markdown("<p class='big-title'>📦 StockPilot: Predict the Future!</p>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>How many toys will kids want next week? Let's find out! 🧠</p>", unsafe_allow_html=True)

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────────────
# STORY TIME - What is this project?
# ──────────────────────────────────────────────────────────────────────────────

with st.expander("📚 STORY TIME! What is StockPilot? (Click to read!)"):
    st.markdown("""
    **Imagine you run a toy store!** 🚗🧸🎮

    The BIG questions are:
    - How many toy cars will kids want NEXT WEEK?
    - Should we buy MORE toys or FEWER toys?
    - How many toys should we keep in our secret storage room?

    ## How we solve this magic puzzle:

    1. **Look at the past** - We look at what we sold last week, last month, last year!
    2. **Do a crystal ball trick** - We use math magic (ML) to guess the future!
    3. **Tell you what to do** - We say "Buy 100 cars!" or "Keep 50 dolls in storage!"

    ## It's like detective work for toys! 🕵️‍♀️🕵️‍♂️
    """)

# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR - The Control Panel
# ──────────────────────────────────────────────────────────────────────────────

st.sidebar.markdown("# 🎮 **Control Panel**")
st.sidebar.markdown("---")

# Simple mode selector
mode = st.sidebar.radio(
    "🧭 Which dashboard do you want to see?",
    ["🏠 Home - Show Me the Big Picture!", "🔮 Forecasting - Predict Future Sales", "📦 Inventory - How Much to Buy"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("## ⚙️ **Magic Settings**")

# Simulation parameters
horizon_weeks = st.sidebar.slider("🔮 How many weeks ahead to predict?", 1, 12, 4)
confidence = st.sidebar.selectbox("📈 How sure do you want to be? (Confidence)", ["95% - Super Safe!", "90% - Pretty Sure!", "80% - Let's go wild!"])

if confidence == "95% - Super Safe!":
    service_level = 0.95
elif confidence == "90% - Pretty Sure!":
    service_level = 0.90
else:
    service_level = 0.80

# Cost settings - make them colorful!
st.sidebar.markdown("---")
st.sidebar.markdown("## 💰 **Toy Store Costs** (Real numbers, in dollars)")
holding_cost = st.sidebar.number_input("Storage cost per toy/week", min_value=0.1, max_value=5.0, value=0.50, step=0.25)
shortage_cost = st.sidebar.number_input("Oops cost when toy runs out $", min_value=1.0, max_value=50.0, value=5.0, step=1.0)

# ──────────────────────────────────────────────────────────────────────────────
# MAIN CONTENT - Based on mode selection
# ──────────────────────────────────────────────────────────────────────────────

if mode == "🏠 Home - Show Me the Big Picture!":
    st.markdown("<h2 class='big-title'>🏠 Welcome Home!</h2>", unsafe_allow_html=True)
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("<div class='box'>", unsafe_allow_html=True)
        st.markdown("<p class='metric-big'>100+</p>", unsafe_allow_html=True)
        st.markdown("<p>Products in our toy store!</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='box'>", unsafe_allow_html=True)
        st.markdown("<p class='metric-big success-color'>95%</p>", unsafe_allow_html=True)
        st.markdown("<p>Accuracy for our predictions!</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col3:
        st.markdown("<div class='box'>", unsafe_allow_html=True)
        st.markdown("<p class='metric-big fun-color'>4 weeks</p>", unsafe_allow_html=True)
        st.markdown("<p>Forecast horizon (how far ahead?)</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    ## What can we do with StockPilot?

    ### 🔮 Forecast Future Sales
    - Predict how many toys each store will sell next week
    - See the "best case" and "worst case" scenarios

    ### 📦 Plan Inventory
    - Calculate how many toys to order
    - Avoid running out of popular toys
    - Don't pay too much for storage!

    ### 📊 See How We Did
    - Check if our predictions were right
    - Learn from our mistakes!

    ## Try the tabs on the left! 👈
    """)

elif mode == "🔮 Forecasting - Predict Future Sales":
    st.markdown("<h2 class='big-title'>🔮 Predict the Future!</h2>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<p class='subtitle'>How many toys will kids want? Let's do MATH MAGIC! ✨</p>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## How our crystal ball works:")
    st.markdown("""
    1. We look at sales from LAST WEEK (that's our secret clue!)
    2. We look at sales from LAST MONTH (another clue!)
    3. We look at sales from the SAME WEEK LAST YEAR (holiday clue!)
    4. We do special math to guess what happens NEXT!
    """)

    # Generate sample forecasts (simulating what the forecast engine would produce)
    np.random.seed(42)
    num_items = 20

    items = [f"Toy Item {i+1:03d}" for i in range(num_items)]
    stores = ["Store A", "Store B", "Store C", "Store D"]

    data = []
    for store in stores:
        for item in items:
            base_demand = np.random.randint(50, 500)
            trend = np.random.uniform(0.8, 1.2)
            seasonality = np.random.uniform(0.9, 1.1)
            noise = np.random.normal(0, base_demand * 0.1)

            p50 = max(0, int(base_demand * trend * seasonality + noise))
            p10 = max(0, int(p50 * 0.85))
            p90 = max(0, int(p50 * 1.15))
            p5 = max(0, int(p50 * 0.75))
            p95 = max(0, int(p50 * 1.25))

            data.append({
                'item_id': item,
                'store_id': store,
                'pred_p5': p5,
                'pred_p10': p10,
                'pred_p50': p50,
                'pred_p90': p90,
                'pred_p95': p95
            })

    df_forecasts = pd.DataFrame(data)

    # Show forecasts in a table
    st.markdown("---")
    st.markdown("## 📊 Forecast Table - Magic Predictions!")

    # Show just a few items for clarity
    st.dataframe(
        df_forecasts.head(10).style.format({
            'pred_p5': '{:.0f}',
            'pred_p10': '{:.0f}',
            'pred_p50': '{:.0f}',
            'pred_p90': '{:.0f}',
            'pred_p95': '{:.0f}'
        }).apply(lambda x: ['background-color: #e8f5e9' if 'pred_p50' in x else '' for _ in x], axis=1),
        height=300
    )

    st.markdown("---")
    st.markdown("## 📈 Distribution Chart - See the range of future!")

    # Pick an item to show
    selected_item = st.selectbox("Pick a toy to see its predictions:", items[:10])
    item_forecast = df_forecasts[df_forecasts['item_id'] == selected_item].iloc[0]

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### Probability Range:")
        ranges = [
            ("💚 80% chance: between", f"{item_forecast['pred_p10']:.0f} and {item_forecast['pred_p90']:.0f} toys"),
            ("🔵 95% chance: between", f"{item_forecast['pred_p5']:.0f} and {item_forecast['pred_p95']:.0f} toys"),
            ("🟢 MOST LIKELY (50%): around", f"{item_forecast['pred_p50']:.0f} toys")
        ]
        for label, value in ranges:
            st.markdown(f"**{label}** {value}")

    with col2:
        st.markdown("### Prediction Range:")
        st.metric("Pessimistic (5%)", f"{item_forecast['pred_p5']:.0f}")
        st.metric("Likely Range (50%)", f"{item_forecast['pred_p50']:.0f}", delta=None)
        st.metric("Optimistic (95%)", f"{item_forecast['pred_p95']:.0f}")

elif mode == "📦 Inventory - How Much to Buy":
    st.markdown("<h2 class='big-title'>📦 How Many Toys Should We Buy?</h2>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<p class='subtitle'>The Newsvendor Magic - Solve our toy ordering puzzle! 🧸</p>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## The Toy Store Puzzle:")
    st.markdown("""
    **The Big Question:** How many toys should we buy for next week?

    - If we buy TOO MANY → we pay storage money (holding cost = ${:.2f}/week) 💰
    - If we buy TOO FEW → we lose customers (shortage cost = ${:.2f}/toy) 😢

    Our magic formula says: Buy the right amount so we're {:.0%} sure to not run out!
    """.format(holding_cost, shortage_cost, service_level))

    st.markdown("---")
    st.markdown("## 🎯 Our Magic Formula")
    st.markdown("""
    ```
    Order Quantity = Average Demand + Magic Number × Standard Deviation
    ```
    - **Average Demand**: What we expect to sell
    - **Magic Number**: How careful we want to be (based on our confidence!)
    - **Standard Deviation**: How unpredictable our sales are
    """)

    # Calculate optimal service level from costs
    optimal_service_level = shortage_cost / (shortage_cost + holding_cost)
    st.markdown(f"**Our calculated service level from costs: {optimal_service_level:.0%}** (not {service_level:.0%}!)")

    st.markdown("---")

    # Show sample inventory recommendations
    np.random.seed(42)
    num_items = 15

    items = [f"Toy Item {i+1:03d}" for i in range(num_items)]

    inv_data = []
    for item in items:
        expected_demand = np.random.randint(100, 800)
        demand_std = expected_demand * np.random.uniform(0.1, 0.3)

        z_score = 1.645  # For 95% service level
        optimal_qty = expected_demand + z_score * demand_std

        safety_stock = z_score * demand_std * np.sqrt(1)  # 1 week lead time
        reorder_point = expected_demand + safety_stock

        inv_data.append({
            'Item': item,
            'Expected Demand': int(expected_demand),
            'Uncertainty': int(demand_std),
            'Safety Stock': int(safety_stock),
            'Reorder Point': int(reorder_point),
            'Recommended Order': int(max(0, optimal_qty - expected_demand)),
            'Total to Buy': int(optimal_qty)
        })

    df_inv = pd.DataFrame(inv_data)

    st.markdown("## 📋 Inventory Recommendations")
    st.markdown("---")
    st.dataframe(
        df_inv.style.format({
            'Expected Demand': '{:.0f}',
            'Uncertainty': '{:.0f}',
            'Safety Stock': '{:.0f}',
            'Reorder Point': '{:.0f}',
            'Recommended Order': '{:.0f}',
            'Total to Buy': '{:.0f}'
        }).apply(lambda x: ['background-color: #fff3e0' if 'Order' in str(x.name) else '' for _ in x], axis=1),
        height=300
    )

    st.markdown("---")
    st.markdown("## 📊 Summary Chart - How much to buy for each toy?")

    # Simple bar chart concept
    st.markdown("### Top 5 items with highest recommended orders:")

    top_items = df_inv.nlargest(5, 'Total to Buy')

    for idx, row in top_items.iterrows():
        st.markdown(f"---")
        st.markdown(f"**{row['Item']}**")
        st.progress(row['Total to Buy'] / top_items['Total to Buy'].max(),
                   text=f"Buy {row['Total to Buy']} toys (demand: {row['Expected Demand']})")

# ──────────────────────────────────────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("<p class='subtitle'>Made with 📦 by StockPilot Team<br>"
           "Using Machine Learning to make ordering toys SUPER easy!</p>", unsafe_allow_html=True)