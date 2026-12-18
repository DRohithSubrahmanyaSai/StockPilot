"""
StockPilot Dashboard - Demand Forecasting & Inventory Optimization

Professional dashboard for probabilistic demand forecasting and inventory optimization.
Integrates with forecast_engine and inventory_engine for real-time data.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib

# ──────────────────────────────────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="StockPilot - Demand Forecasting & Inventory",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "StockPilot - AI-Powered Demand Forecasting & Inventory Optimization<br>Version 1.0",
        'Get Help': 'https://docs.stockpilot.ai',
        'Report a bug': 'https://github.com/stockpilot'
    }
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom Styles - Luxury Theme
# ──────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    :root {
        --primary: #0EA5E9;
        --primary-dark: #0284C7;
        --secondary: #F59E0B;
        --success: #10B981;
        --danger: #EF4444;
        --background: #F8FAFC;
        --card-bg: #FFFFFF;
        --text-primary: #1E293B;
        --text-secondary: #64748B;
        --border: #E2E8F0;
        --grid-line: #F1F5F9;
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --primary: #38BDF8;
            --background: #0F172A;
            --card-bg: #1E293B;
            --text-primary: #F1F5F9;
            --text-secondary: #94A3B8;
            --border: #334155;
            --grid-line: #1E293B;
        }
    }

    .main {
        background-color: var(--background);
    }

    .metric-card {
        background: linear-gradient(135deg, var(--card-bg) 0%, #F0FDF4 100%);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06);
        transition: transform 0.2s, box-shadow 0.2s;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 15px -3px rgba(0,0,0,0.1), 0 5px 10px -2px rgba(0,0,0,0.05);
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.2;
    }

    .metric-label {
        font-size: 13px;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }

    .card-header {
        font-size: 14px;
        font-weight: 600;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 1px solid var(--border);
    }

    .status-indicator {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
        animation: pulse 2s infinite;
    }

    .status-online {
        background-color: var(--success);
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
    }

    .status-pending {
        background-color: var(--secondary);
        box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7);
    }

    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4); }
        70% { box-shadow: 0 0 0 10px rgba(16, 185, 129, 0); }
        100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    .section-title {
        font-size: 24px;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        gap: 12px;
    }

    . Divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--primary), transparent);
        margin: 32px 0;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# Paths Configuration
# ──────────────────────────────────────────────────────────────────────────────

BASE_PATH = Path(__file__).parent.parent
DATA_PATH = BASE_PATH / "data" / "processed"
REPORTS_PATH = BASE_PATH / "reports"
INVENTORY_DATA_PATH = Path("d:/dataanalystprojects/data/processed/inventory_recommendations.parquet")

# ──────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_inventory_data():
    """Load inventory recommendations from parquet file."""
    try:
        if INVENTORY_DATA_PATH.exists():
            df = pd.read_parquet(INVENTORY_DATA_PATH)
            return df
    except Exception as e:
        st.warning(f"Could not load inventory data: {e}")
    return None

@st.cache_data
def load_model_info():
    """Load model metrics and info."""
    model_info_path = REPORTS_PATH / "model_info.json"
    if model_info_path.exists():
        with open(model_info_path) as f:
            return json.load(f)
    return None

def format_number(val, decimals=0):
    """Format number with commas and decimals."""
    if isinstance(val, (int, float)):
        if decimals == 0:
            return f"{val:,.0f}"
        return f"{val:,.{decimals}f}"
    return str(val)

def create_metric_card(label, value, delta=None, icon="📊"):
    """Create a styled metric card."""
    delta_color = "success" if delta and delta > 0 else "danger" if delta else None

    html = f"""
    <div class="metric-card">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div>
                <div class="card-header">{icon}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
                {f'<div style="color: {"#10B981" if delta_color == "success" else "#EF4444"}; font-size: 12px; margin-top: 4px;">Δ {delta:+.1%}</div>' if delta is not None else ''}
            </div>
        </div>
    </div>
    """
    return html

# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────

col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("<h1 style='font-size: 32px; font-weight: 700; color: var(--text-primary); margin: 0;'>📦 StockPilot</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: var(--text-secondary); font-size: 16px; margin: 8px 0 0 0;'>Demand Forecasting & Inventory Optimization</p>", unsafe_allow_html=True)
with col2:
    latest_update = datetime.now().strftime("%Y-%m-%d %H:%M")
    st.markdown(f"<div style='text-align: right; color: {st.session_state.get('theme_color', '#64748B')}; font-size: 14px;'>🕒 Last updated: {latest_update}</div>", unsafe_allow_html=True)

st.markdown("---")

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────

st.sidebar.markdown("### 📊 Dashboard Mode")
mode = st.sidebar.radio(
    "",
    ["🏠 Home Overview", "🔮 Demand Forecasting", "📦 Inventory Optimization", "📈 Analytics & Insights"],
    index=0
)

st.sidebar.markdown("---")

# Cost Parameters
st.sidebar.markdown("### 💰 Cost Parameters")
holding_cost = st.sidebar.number_input(
    "Holding Cost ($/unit/week)",
    min_value=0.1,
    max_value=5.0,
    value=0.50,
    step=0.10,
    help="Cost to store one unit per week"
)
shortage_cost = st.sidebar.number_input(
    "Shortage Cost ($/unit)",
    min_value=1.0,
    max_value=100.0,
    value=5.0,
    step=1.0,
    help="Cost when demand exceeds supply"
)

# Service level calculation
optimal_service_level = shortage_cost / (shortage_cost + holding_cost)
st.sidebar.markdown(f"\n**🔢 Optimal Service Level**: {optimal_service_level:.0%}")

# Forecast Settings
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔮 Forecast Settings")
horizon_weeks = st.sidebar.slider("Forecast Horizon (weeks)", 1, 12, 4)
confidence = st.sidebar.selectbox("Confidence Level", ["95%", "90%", "80%"])

conf_map = {"95%": 0.95, "90%": 0.90, "80%": 0.80}
service_level = conf_map[confidence]

# ──────────────────────────────────────────────────────────────────────────────
# Main Content
# ──────────────────────────────────────────────────────────────────────────────

if mode == "🏠 Home Overview":
    st.markdown("<h2 style='font-size: 28px; font-weight: 700; color: var(--text-primary);'>🏠 Home Overview</h2>", unsafe_allow_html=True)

    # Load data
    inventory_df = load_inventory_data()

    if inventory_df is not None:
        # Key Metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(create_metric_card(
                "Total Items",
                format_number(inventory_df['item_id'].nunique()),
                icon="📦"
            ), unsafe_allow_html=True)

        with col2:
            total_recommendations = inventory_df['order_quantity'].sum()
            st.markdown(create_metric_card(
                "Total Orders",
                format_number(total_recommendations),
                icon="🛒"
            ), unsafe_allow_html=True)

        with col3:
            avg_service_level = inventory_df['service_level'].mean()
            st.markdown(create_metric_card(
                "Avg Service Level",
                f"{avg_service_level:.1%}",
                icon="🎯"
            ), unsafe_allow_html=True)

        with col4:
            avg_cost = inventory_df['total_cost'].mean()
            st.markdown(create_metric_card(
                "Avg Weekly Cost",
                f"${avg_cost:.2f}",
                icon="💰"
            ), unsafe_allow_html=True)

        st.markdown("---")

        # Inventory Status Distribution
        st.markdown("<h3 style='font-size: 20px; font-weight: 600; color: var(--text-primary);'>📊 Inventory Status Distribution</h3>", unsafe_allow_html=True)

        # Create sample data for visualization if needed
        if 'stockout_risk' in inventory_df.columns:
            # Stockout risk distribution
            fig = px.histogram(
                inventory_df,
                x='stockout_risk',
                nbins=20,
                title="Stockout Risk Distribution",
                color_discrete_sequence=['#0EA5E9', '#F59E0B', '#10B981']
            )
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#64748B')
            )
            st.plotly_chart(fig, use_container_width=True)

        # Top Recommendations Table
        st.markdown("---")
        st.markdown("<h3 style='font-size: 20px; font-weight: 600; color: var(--text-primary);'>🔥 Top 10 Items by Order Quantity</h3>", unsafe_allow_html=True)

        top_items = inventory_df.nlargest(10, 'order_quantity')

        # Create a professional table
        columns = ['item_id', 'store_id', 'expected_demand', 'safety_stock', 'order_quantity', 'stockout_risk']
        display_cols = ['item_id', 'store_id', 'expected_demand', 'safety_stock', 'order_quantity', 'stockout_risk']

        top_items_display = top_items[columns].style.format({
                'expected_demand': '{:,.0f}',
                'safety_stock': '{:,.0f}',
                'order_quantity': '{:,.0f}',
                'stockout_risk': '{:.2%}'
            }).set_properties(**{'text-align': 'center'})

        st.dataframe(top_items_display, height=400)
    else:
        st.warning("⚠️ No inventory data available. Please run the data preparation pipeline first.")
        st.info("Run: `python -m src.data_prep` or `python -m src.forecast_engine`")

elif mode == "🔮 Demand Forecasting":
    st.markdown("<h2 style='font-size: 28px; font-weight: 700; color: var(--text-primary);'>🔮 Demand Forecasting</h2>", unsafe_allow_html=True)

    inventory_df = load_inventory_data()

    if inventory_df is not None:
        # Forecast Distribution
        st.markdown("---")
        st.markdown("<h3 style='font-size: 20px; font-weight: 600; color: var(--text-primary);'>📈 Forecast Distribution by Item</h3>", unsafe_allow_html=True)

        # Sample a few items for detailed view
        sample_items = inventory_df['item_id'].unique()[:5].tolist()
        selected_item = st.selectbox("Select item to analyze:", sample_items if sample_items else inventory_df['item_id'].unique()[:5])

        item_data = inventory_df[inventory_df['item_id'] == selected_item]

        # Expected Demand vs Order Quantity
        col1, col2 = st.columns([2, 1])

        with col1:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=item_data['store_id'],
                y=item_data['expected_demand'],
                name='Expected Demand',
                marker_color='#38BDF8'
            ))
            fig.add_trace(go.Bar(
                x=item_data['store_id'],
                y=item_data['safety_stock'],
                name='Safety Stock',
                marker_color='#F59E0B'
            ))
            fig.update_layout(
                barmode='stack',
                title=f"Demand for {selected_item}",
                xaxis_title="Store",
                yaxis_title="Units",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#64748B')
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            total_demand = item_data['expected_demand'].sum()
            total_order = item_data['order_quantity'].sum()

            st.markdown("<div style='background: linear-gradient(135deg, #F0FDF4 0%, #FFFFFF 100%); border-radius: 12px; padding: 20px; border-left: 4px solid #10B981;'>", unsafe_allow_html=True)
            st.markdown(f"**📊 Summary for {selected_item}**")
            st.markdown(f"- **Total Expected Demand**: {total_demand:,.0f}")
            st.markdown(f"- **Total Order Qty**: {total_order:,.0f}")
            st.markdown(f"- **Safety Stock**: {item_data['safety_stock'].sum():,.0f}")
            if item_data['stockout_risk'].mean() > 0:
                st.markdown(f"- **Avg Stockout Risk**: {item_data['stockout_risk'].mean():.1%}")
            st.markdown("</div>", unsafe_allow_html=True)

        # Forecast Accuracy Metrics
        st.markdown("---")
        model_info = load_model_info()
        if model_info and 'metrics' in model_info:
            st.markdown("<h3 style='font-size: 20px; font-weight: 600; color: var(--text-primary);'>🎯 Model Performance</h3>", unsafe_allow_html=True)

            metrics_df = pd.DataFrame([
                {'Horizon': h.replace('h', 'H') + '-1', 'RMSSE': m.get('rmsse', 0), 'RMSE': m.get('rmse', 0)}
                for h, m in model_info['metrics'].items()
            ])

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=metrics_df['Horizon'],
                y=metrics_df['RMSSE'],
                name='RMSSE',
                marker_color='#8B5CF6'
            ))
            fig.update_layout(
                title="Root Mean Squared Logarithmic Error (RMSSE)",
                xaxis_title="Horizon",
                yaxis_title="RMSSE",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#64748B')
            )
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("⚠️ No forecast data available.")

elif mode == "📦 Inventory Optimization":
    st.markdown("<h2 style='font-size: 28px; font-weight: 700; color: var(--text-primary);'>📦 Inventory Optimization</h2>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<h3 style='font-size: 20px; font-weight: 600; color: var(--text-primary);'>⚖️ Newsvendor Optimization Parameters</h3>", unsafe_allow_html=True)

    # Explain the model
    st.markdown("""
    The **Newsvendor Model** determines optimal order quantities by balancing:
    - **Holding Cost**: Cost to store unsold items
    - **Shortage Cost**: Cost of lost sales when understocked

    Optimal order quantity = Q* where P(Demand ≤ Q*) = Shortage Cost / (Shortage Cost + Holding Cost)
    """)

    inventory_df = load_inventory_data()

    if inventory_df is not None:
        # Cost Breakdown
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("<div style='background: linear-gradient(135deg, #FEF3C7 0%, #FFFFFF 100%); border-radius: 12px; padding: 20px; border-left: 4px solid #F59E0B;'>", unsafe_allow_html=True)
            st.markdown("**📦 Holding Cost Impact**")
            total_holding = inventory_df['expected_holding_cost'].sum()
            st.markdown(f"- **Total Expected Holding Cost**: ${total_holding:,.2f}/week")
            avg_holding = inventory_df['expected_holding_cost'].mean()
            st.markdown(f"- **Avg per Item**: ${avg_holding:.2f}/week")
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown("<div style='background: linear-gradient(135deg, #FEE2E2 0%, #FFFFFF 100%); border-radius: 12px; padding: 20px; border-left: 4px solid #EF4444;'>", unsafe_allow_html=True)
            st.markdown("**⚠️ Shortage Cost Impact**")
            total_shortage = inventory_df['expected_shortage_cost'].sum()
            st.markdown(f"- **Total Expected Shortage Cost**: ${total_shortage:,.2f}/week")
            avg_shortage = inventory_df['expected_shortage_cost'].mean()
            st.markdown(f"- **Avg per Item**: ${avg_shortage:.2f}/week")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")

        # Inventory Metrics
        st.markdown("<h3 style='font-size: 20px; font-weight: 600; color: var(--text-primary);'>📊 Inventory Recommendations</h3>", unsafe_allow_html=True)

        # Key metrics cards
        col1, col2, col3 = st.columns(3)

        with col1:
            total_inventory = inventory_df['current_inventory'].sum()
            st.markdown(create_metric_card(
                "Current Inventory",
                format_number(total_inventory),
                icon="📋"
            ), unsafe_allow_html=True)

        with col2:
            total_safety = inventory_df['safety_stock'].sum()
            st.markdown(create_metric_card(
                "Safety Stock",
                format_number(total_safety),
                icon="🛡️"
            ), unsafe_allow_html=True)

        with col3:
            total_orders = inventory_df['order_quantity'].sum()
            st.markdown(create_metric_card(
                "Total Orders",
                format_number(total_orders),
                icon="🛒"
            ), unsafe_allow_html=True)

        # Detailed Inventory Table with Conditional Formatting
        st.markdown("---")

        # Reorder priority based on stockout risk
        inventory_df['priority'] = inventory_df['stockout_risk'].rank(ascending=False)
        inventory_df_sorted = inventory_df.sort_values('stockout_risk', ascending=False)

        display_cols = ['item_id', 'store_id', 'expected_demand', 'current_inventory',
                        'safety_stock', 'reorder_point', 'order_quantity', 'stockout_risk']

        def highlight_stockout_risk(val):
            if val > 0.3:
                return 'background-color: #fee2e2'
            elif val > 0.1:
                return 'background-color: #fef3c7'
            return ''

        st.dataframe(
            inventory_df_sorted[display_cols]
                .style.format({
                    'expected_demand': '{:,.0f}',
                    'current_inventory': '{:,.0f}',
                    'safety_stock': '{:,.0f}',
                    'reorder_point': '{:,.0f}',
                    'order_quantity': '{:,.0f}',
                    'stockout_risk': '{:.1%}'
                })
                .map(highlight_stockout_risk, subset=['stockout_risk'])
                .set_properties(**{'text-align': 'center'}),
            height=500
        )

    else:
        st.warning("⚠️ No inventory data available.")

else:  # Analytics & Insights
    st.markdown("<h2 style='font-size: 28px; font-weight: 700; color: var(--text-primary);'>📈 Analytics & Insights</h2>", unsafe_allow_html=True)

    inventory_df = load_inventory_data()

    if inventory_df is not None:
        # Inventory Analysis Charts
        col1, col2 = st.columns(2)

        with col1:
            # Order Quantity Distribution
            fig = px.histogram(
                inventory_df,
                x='order_quantity',
                nbins=20,
                title="Order Quantity Distribution",
                color_discrete_sequence=['#0EA5E9', '#0284C7']
            )
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#64748B')
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Store-wise Total Orders
            store_orders = inventory_df.groupby('store_id')['order_quantity'].sum().sort_values(ascending=False)
            fig = go.Figure(go.Bar(
                x=store_orders.index,
                y=store_orders.values,
                marker_color='#10B981'
            ))
            fig.update_layout(
                title="Orders by Store",
                xaxis_title="Store",
                yaxis_title="Total Order Quantity",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#64748B')
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # Correlation Analysis
        st.markdown("<h3 style='font-size: 20px; font-weight: 600; color: var(--text-primary);'>🔬 Correlation Insights</h3>", unsafe_allow_html=True)

        numeric_cols = ['expected_demand', 'demand_std', 'safety_stock', 'order_quantity', 'stockout_risk']
        corr_matrix = inventory_df[numeric_cols].corr()

        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu',
            zmid=0,
            colorbar=dict(thickness=10)
        ))
        fig.update_layout(
            title="Correlation Matrix",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#64748B'),
            width=700,
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

        # Key Insights
        st.markdown("---")
        st.markdown("<h3 style='font-size: 20px; font-weight: 600; color: var(--text-primary);'>💡 Key Insights</h3>", unsafe_allow_html=True)

        insights = []

        # High stockout risk items
        high_risk = inventory_df[inventory_df['stockout_risk'] > 0.2]['item_id'].count()
        insights.append(f"**⚠️ {high_risk} items** have high stockout risk (>20%)")

        # High safety stock items
        high_ss = inventory_df[inventory_df['safety_stock'] > inventory_df['safety_stock'].median()]['item_id'].count()
        insights.append(f"**🛡️ {high_ss} items** are above median safety stock")

        avg_stockout = inventory_df['stockout_risk'].mean()
        insights.append(f"**📊 Average stockout risk**: {avg_stockout:.1%}")

        for insight in insights:
            st.markdown(insight)

    else:
        st.warning("⚠️ No data available for analytics.")

# ──────────────────────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("<div style='text-align: center; color: var(--text-secondary); font-size: 14px; padding: 20px;'>", unsafe_allow_html=True)
st.markdown("📦 StockPilot v1.0 | AI-Powered Demand Forecasting & Inventory Optimization")
st.markdown("Made with ❤️ for supply chain excellence")
st.markdown("</div>", unsafe_allow_html=True)