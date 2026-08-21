import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json
from datetime import datetime

# Import modules from src/
from src.database_manager import DatabaseManager
from src.prediction import predict_case
from src.recommendations import get_recommendation
from src.risk_explanation import explain_risk
from src.model_training import train_model

# Page Configuration
st.set_page_config(
    page_title="RiskGuard AI — Intelligent Risk Detection & Decision Support",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply premium modern Stripe-like enterprise light theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    
    /* Global Background and Typography */
    .stApp {
        background-color: #F8FAFC;
        font-family: 'Inter', sans-serif;
    }
    
    /* Left Sidebar Customization */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
        padding-top: 1.5rem;
    }
    
    /* Clean Sidebar navigation selectors */
    section[data-testid="stSidebar"] .stRadio label {
        color: #334155 !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        border-radius: 8px !important;
        padding: 0.55rem 0.85rem !important;
        transition: all 0.2s ease;
        margin-bottom: 0.25rem !important;
    }
    
    section[data-testid="stSidebar"] .stRadio label:hover {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
    }
    
    /* Heading Typography styling */
    h1, h2, h3, h4, h5, h6 {
        color: #0F172A !important;
        font-weight: 700 !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: -0.02em !important;
    }
    
    /* Premium Page Header Box */
    .premium-header {
        background-color: #FFFFFF;
        padding: 1.75rem 2.25rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02), 0 1px 2px rgba(0, 0, 0, 0.04);
        margin-bottom: 2rem;
        position: relative;
    }
    .header-title-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .premium-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0;
        letter-spacing: -0.03em !important;
    }
    .premium-subtitle {
        font-size: 0.95rem;
        color: #64748B;
        margin: 0.25rem 0 0 0;
        font-weight: 400;
    }
    
    /* Status Badge styling */
    .status-badge {
        display: inline-flex;
        align-items: center;
        background-color: #ECFDF5;
        color: #047857;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.3rem 0.85rem;
        border-radius: 9999px;
        border: 1px solid #A7F3D0;
    }
    .status-dot {
        height: 6px;
        width: 6px;
        background-color: #10B981;
        border-radius: 50%;
        display: inline-block;
        margin-right: 6px;
    }
    
    /* Premium KPI Card */
    .kpi-card {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02), 0 1px 2px rgba(0, 0, 0, 0.04);
        position: relative;
        overflow: hidden;
        transition: transform 0.22s ease, box-shadow 0.22s ease;
        height: 140px; /* Fixed height for exact equal-height alignment */
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.04), 0 4px 6px -2px rgba(0, 0, 0, 0.02);
    }
    .kpi-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .kpi-icon {
        font-size: 1.15rem;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0;
        line-height: 1.1;
        letter-spacing: -0.03em !important;
    }
    .kpi-desc {
        font-size: 0.75rem;
        color: #94A3B8;
        margin-top: 0.25rem;
        margin-bottom: 0;
        font-weight: 500;
        line-height: 1.2;
    }
    
    /* Premium Content Cards */
    .content-card {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.02);
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to render a custom premium header
def render_premium_header(title, subtitle):
    st.markdown(f"""
        <div class="premium-header">
            <div class="header-title-container">
                <div>
                    <h1 class="premium-title">{title}</h1>
                    <p class="premium-subtitle">{subtitle}</p>
                </div>
                <div class="status-badge">
                    <span class="status-dot"></span>System Operational
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

# Helper function to render a custom premium KPI card
def render_premium_kpi(label, value, icon, description, accent_color="#3B82F6"):
    st.markdown(f"""
        <div class="kpi-card" style="border-top: 4px solid {accent_color};">
            <div class="kpi-header">
                <span class="kpi-label">{label}</span>
                <span class="kpi-icon">{icon}</span>
            </div>
            <div>
                <p class="kpi-value">{value}</p>
                <p class="kpi-desc">{description}</p>
            </div>
        </div>
    """, unsafe_allow_html=True)

# Helper function to render a unified footer
def render_footer():
    st.markdown("""
        <div style="margin-top: 4rem; padding-top: 1.5rem; border-top: 1px solid #E2E8F0; text-align: center; padding-bottom: 2rem;">
            <p style="margin: 0; font-size: 0.8rem; font-weight: 600; color: #475569;">🛡️ RiskGuard AI &bull; AI-Powered Risk Intelligence</p>
            <p style="margin: 2px 0 0 0; font-size: 0.7rem; color: #94A3B8;">Version 1.0.0 &bull; Synthetic Demo Edition &bull; Hackathon Portfolio Project</p>
        </div>
    """, unsafe_allow_html=True)

# Helper function to configure uniform Plotly visual layouts
def configure_plotly_theme(fig):
    fig.update_layout(
        font_family="Inter, sans-serif",
        font_color="#475569",
        title_font_color="#0F172A",
        title_font_size=15,
        title_font_family="Inter, sans-serif",
        title_font_weight=700,
        legend_title_font_color="#0F172A",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(t=50, b=20, l=30, r=30)
    )
    fig.update_xaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0", tickfont=dict(size=10, color="#64748B"))
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0", tickfont=dict(size=10, color="#64748B"))
    return fig

# Initialize Database Manager
db = DatabaseManager()

# Ensure model and metrics exist
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "risk_model.pkl")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "models", "model_metrics.json")
if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
    with st.spinner("Initializing machine learning model on synthetic dataset..."):
        train_model()

# Load model metrics cached
@st.cache_data
def load_cached_metrics(path):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None

metrics = load_cached_metrics(METRICS_PATH)

# Helper function to style DataFrame rows/cells
def style_risk_dataframe(df_to_style):
    """
    Applies background highlighting to Risk Level cells and formats amount/percentages.
    """
    def get_color(val):
        clean_val = str(val).replace(" Risk", "").strip()
        if clean_val == "Low":
            return 'background-color: #DEF7EC; color: #03543F; font-weight: bold; border-radius: 4px;'
        elif clean_val == "Medium":
            return 'background-color: #FEF3C7; color: #92400E; font-weight: bold; border-radius: 4px;'
        elif clean_val == "High":
            return 'background-color: #FDE8E8; color: #9B1C1C; font-weight: bold; border-radius: 4px;'
        return ''
    
    # Format float columns dynamically
    formatters = {}
    if 'Amount' in df_to_style.columns:
        formatters['Amount'] = '${:,.2f}'
    if 'Amount ($)' in df_to_style.columns:
        formatters['Amount ($)'] = '${:,.2f}'
    if 'Risk Score' in df_to_style.columns:
        formatters['Risk Score'] = '{:.1f}%'
    if 'Score (%)' in df_to_style.columns:
        formatters['Score (%)'] = '{:.1f}%'
    if 'Score' in df_to_style.columns:
        formatters['Score'] = '{:.1f}%'
        
    styler = df_to_style.style.format(formatters)
    
    subset_col = None
    if 'Risk Level' in df_to_style.columns:
        subset_col = 'Risk Level'
    elif 'risk_level' in df_to_style.columns:
        subset_col = 'risk_level'
        
    if subset_col:
        if hasattr(styler, 'map'):
            styler = styler.map(get_color, subset=[subset_col])
        else:
            styler = styler.applymap(get_color, subset=[subset_col])
            
    return styler


# ----------------- SIDEBAR LAYOUT -----------------
with st.sidebar:
    st.markdown("""
        <div style="padding: 0.5rem 0.5rem 1.5rem 0.5rem; border-bottom: 1px solid #E2E8F0; margin-bottom: 1.5rem;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 1.6rem; line-height: 1;">🛡️</span>
                <span style="font-size: 1.35rem; font-weight: 800; color: #0F172A; letter-spacing: -0.03em;">RiskGuard AI</span>
            </div>
            <p style="color: #64748B; margin: 4px 0 0 0; font-size: 0.8rem; font-weight: 500;">AI-Powered Risk Intelligence</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Styled Radio menu
    navigation_options = {
        "Dashboard": "📊 Dashboard",
        "Risk Assessment": "🔍 Risk Assessment",
        "Risk History": "📋 Risk History",
        "Analytics": "📈 Analytics",
        "Model Performance": "🧠 Model Performance",
        "About": "ℹ️ About"
    }
    
    page_label = st.radio(
        "Navigation Menu",
        options=list(navigation_options.values()),
        label_visibility="collapsed"
    )
    
    # Map label back to key
    page = [k for k, v in navigation_options.items() if v == page_label][0]
    
    # Push bottom container down
    st.markdown("<div style='height: 20vh;'></div>", unsafe_allow_html=True)
    
    # Bottom Sidebar status card
    st.markdown("""
        <div style="padding: 12px; background-color: #F8FAFC; border-radius: 8px; border: 1px solid #E2E8F0; margin-bottom: 1.5rem;">
            <p style="margin: 0; font-size: 0.78rem; font-weight: 700; color: #334155; text-transform: uppercase; letter-spacing: 0.05em;">AI Risk Intelligence</p>
            <p style="margin: 2px 0 0 0; font-size: 0.75rem; color: #64748B;">Model: <code style="font-size:0.7rem; background:#E2E8F0; padding:1px 4px; border-radius:3px; color:#475569; font-family: monospace;">Random Forest</code></p>
            <div style="display: flex; align-items: center; gap: 6px; margin-top: 8px;">
                <span style="color: #10B981; font-size: 0.75rem; line-height: 1;">●</span>
                <span style="font-size: 0.75rem; font-weight: 600; color: #047857; text-transform: uppercase; letter-spacing: 0.05em;">Operational</span>
            </div>
        </div>
    """, unsafe_allow_html=True)


# ----------------- PAGE: DASHBOARD -----------------
if page == "Dashboard":
    render_premium_header(
        "Dashboard Overview",
        "Assess transactions, understand risk drivers, and make faster compliance decisions."
    )
    
    records = db.get_assessments(sort_by="timestamp_desc")
    
    if not records:
        st.info("No assessments loaded in history database. Navigate to the 'Risk Assessment' screen to run an audit.")
    else:
        df = pd.DataFrame(records)
        
        # Calculate statistics
        total_cases = len(df)
        low_cases = len(df[df['risk_level'] == 'Low'])
        med_cases = len(df[df['risk_level'] == 'Medium'])
        high_cases = len(df[df['risk_level'] == 'High'])
        avg_score = df['risk_score'].mean()
        
        # Get count of today's cases
        today_str = datetime.now().strftime("%Y-%m-%d")
        today_cases = len(df[df['timestamp'].str.startswith(today_str)])
        today_desc = f"+{today_cases} audited today" if today_cases > 0 else "0 added today"
        
        high_desc = "Requires manual review" if high_cases > 0 else "No flags detected"
        
        # KPI Grid Row
        kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
        with kpi_col1:
            render_premium_kpi("Total Audited Cases", f"{total_cases}", "💼", today_desc, "#3B82F6")
        with kpi_col2:
            render_premium_kpi("Low Risk Cases", f"{low_cases}", "🟢", "Secure / Auto-pass", "#10B981")
        with kpi_col3:
            render_premium_kpi("Medium Risk Cases", f"{med_cases}", "🟡", "Verification pending", "#F59E0B")
        with kpi_col4:
            render_premium_kpi("High Risk Cases", f"{high_cases}", "🔴", high_desc, "#EF4444")
        with kpi_col5:
            render_premium_kpi("Avg Risk Score", f"{avg_score:.1f}%", "📊", "Across audited cases", "#6366F1")
            
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        # Plotly Visualizations Row
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Risk Distribution</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Proportion of low, medium, and high-risk case classifications.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                fig_dist = px.pie(
                    df, 
                    names='risk_level', 
                    color='risk_level',
                    color_discrete_map={'Low': '#10B981', 'Medium': '#F59E0B', 'High': '#EF4444'},
                    hole=0.6
                )
                fig_dist.update_traces(
                    textinfo='percent', 
                    hoverinfo='label+percent',
                    textfont_size=11,
                    marker=dict(line=dict(color='#FFFFFF', width=2))
                )
                fig_dist.update_layout(
                    margin=dict(t=20, b=10, l=10, r=10),
                    height=240,
                    showlegend=True,
                    legend=dict(
                        orientation="h", 
                        yanchor="bottom", 
                        y=-0.1, 
                        xanchor="center", 
                        x=0.5,
                        font=dict(size=10, color="#475569")
                    )
                )
                configure_plotly_theme(fig_dist)
                st.plotly_chart(fig_dist, use_container_width=True)
            
        with chart_col2:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Risk Trend</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Risk assessment audit volume and average score over time.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                df['date'] = pd.to_datetime(df['timestamp']).dt.date
                trend_df = df.groupby('date').agg(
                    cases_count=('case_id', 'size'),
                    avg_score=('risk_score', 'mean')
                ).reset_index().sort_values('date')
                
                fig_trend = go.Figure()
                fig_trend.add_trace(go.Bar(
                    x=trend_df['date'],
                    y=trend_df['cases_count'],
                    name="Audit Count",
                    marker_color='#DDE8FA',
                    yaxis='y',
                    marker_line_width=0,
                    hoverinfo="x+y"
                ))
                fig_trend.add_trace(go.Scatter(
                    x=trend_df['date'],
                    y=trend_df['avg_score'],
                    name="Avg Risk (%)",
                    line=dict(color='#4F46E5', width=3),
                    mode='lines+markers',
                    marker=dict(size=5, color='#4F46E5', line=dict(color='#FFFFFF', width=1)),
                    yaxis='y2',
                    hoverinfo="x+y"
                ))
                
                fig_trend.update_layout(
                    yaxis=dict(title=dict(text="Cases Audited", font=dict(size=9)), showgrid=True),
                    yaxis2=dict(title=dict(text="Average Score (%)", font=dict(size=9)), overlaying="y", side="right", range=[0, 100], showgrid=False),
                    margin=dict(t=20, b=10, l=10, r=10),
                    height=240,
                    legend=dict(
                        orientation="h", 
                        yanchor="bottom", 
                        y=-0.15, 
                        xanchor="center", 
                        x=0.5,
                        font=dict(size=10, color="#475569")
                    )
                )
                configure_plotly_theme(fig_trend)
                st.plotly_chart(fig_trend, use_container_width=True)
                
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        # Recent Audits styled Section
        st.markdown("""
            <div style="margin-top: 1rem; margin-bottom: 0.8rem;">
                <h3 style="margin: 0; font-size: 1.2rem; font-weight: 700; color: #0F172A;">Recent Risk Assessments</h3>
                <p style="margin: 2px 0 0 0; font-size: 0.82rem; color: #64748B;">Latest audited transactions. Apply filters below to filter the ledger.</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Advanced interactive filtering on Dashboard table
        with st.container(border=True):
            f_col1, f_col2, f_col3 = st.columns([2, 1, 1])
            with f_col1:
                db_search = st.text_input("Search Case ID", placeholder="Search by CASE-100X...", label_visibility="collapsed")
            with f_col2:
                db_level = st.selectbox("Filter Risk", ["All Levels", "Low", "Medium", "High"], label_visibility="collapsed")
            with f_col3:
                db_category = st.selectbox("Filter Category", ["All Categories", "Payment", "Transfer", "Withdrawal", "Refund", "Account Setup"], label_visibility="collapsed")
            
            # Apply Filters
            filtered_df = df.copy()
            if db_search.strip():
                filtered_df = filtered_df[filtered_df['case_id'].str.contains(db_search.strip(), case=False)]
            if db_level != "All Levels":
                filtered_df = filtered_df[filtered_df['risk_level'] == db_level]
            if db_category != "All Categories":
                filtered_df = filtered_df[filtered_df['category'] == db_category]
                
            recent_df = filtered_df.head(5)[['case_id', 'timestamp', 'category', 'transaction_amount', 'risk_score', 'risk_level', 'recommended_action']].copy()
            recent_df.columns = ['Case ID', 'Date & Time', 'Category', 'Amount', 'Risk Score', 'Risk Level', 'Recommended Action']
            
            if recent_df.empty:
                st.info("No matching assessments found in this view.")
            else:
                styled_recent = style_risk_dataframe(recent_df)
                st.dataframe(styled_recent, use_container_width=True, hide_index=True)
                
    render_footer()


# ----------------- PAGE: RISK ASSESSMENT -----------------
elif page == "Risk Assessment":
    render_premium_header(
        "Risk Assessment",
        "Input transaction metrics to generate an explainable risk score and compliance decision guidance."
    )
    
    # Pre-generate Next Case ID
    current_count = db.get_total_cases_count()
    default_case_id = f"CASE-{1001 + current_count}"
    
    # Form Layout Card
    with st.form("assessment_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        
        with col1:
            with st.container(border=True):
                st.markdown("<p style='font-size: 0.95rem; font-weight: 700; color: #0F172A; margin: 0 0 12px 0;'>📁 Transaction Details</p>", unsafe_allow_html=True)
                case_id = st.text_input("Case ID / Transaction Identifier", value=default_case_id, help="A unique case reference identifier.")
                transaction_amount = st.number_input("Transaction Amount ($ USD)", min_value=0.0, step=10.0, value=250.0, format="%.2f", help="Transaction value in dollars.")
                category = st.selectbox("Transaction Category", ["Payment", "Transfer", "Withdrawal", "Refund", "Account Setup"], index=0, help="Specify the operational category.")
                customer_age = st.number_input("Customer Age (Years)", min_value=18, max_value=120, value=35, step=1, help="Age of account holder.")
                
        with col2:
            with st.container(border=True):
                st.markdown("<p style='font-size: 0.95rem; font-weight: 700; color: #0F172A; margin: 0 0 12px 0;'>🔍 Incident Signals</p>", unsafe_allow_html=True)
                previous_issues = st.number_input("Previous Incidents / Chargebacks", min_value=0, max_value=50, value=0, step=1, help="Count of previous risk incidents on this account.")
                failed_attempts = st.number_input("Failed Access / Transaction Attempts", min_value=0, max_value=50, value=0, step=1, help="Authentication or pin verification failures.")
                delay_days = st.number_input("Settlement Delay (Days)", min_value=0, max_value=365, value=0, step=1, help="Total days since transaction entry.")
                unusual_activity = st.selectbox("System Flagged Unusual Activity?", ["No", "Yes"], index=0, help="Has our behavior analytics system flagged this activity session as anomalous?")
                
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        
        with st.container(border=True):
            st.markdown("<p style='font-size: 0.95rem; font-weight: 700; color: #0F172A; margin: 0 0 10px 0;'>✍️ Auditor Context</p>", unsafe_allow_html=True)
            additional_notes = st.text_area("Auditor Notes", placeholder="Provide context, compliance concerns, or behavioral details...", help="Optional investigator notes.")
            
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔍 Analyze Risk Profile", use_container_width=True)
        
    if submitted:
        # Validate Inputs
        errors = []
        if not case_id.strip():
            errors.append("Validation Error: Case ID cannot be blank.")
        if transaction_amount < 0:
            errors.append("Validation Error: Transaction Amount cannot be negative.")
        if customer_age < 18 or customer_age > 120:
            errors.append("Validation Error: Customer Age must be between 18 and 120.")
        if previous_issues < 0 or failed_attempts < 0 or delay_days < 0:
            errors.append("Validation Error: Counter fields (Issues, Attempts, Delays) cannot be negative.")
            
        # Check uniqueness of Case ID
        if case_id.strip() and db.get_case_by_id(case_id.strip()) is not None:
            errors.append(f"Persistence Error: A case with ID '{case_id.strip()}' already exists. Please provide a unique identifier.")
            
        if errors:
            for err in errors:
                st.error(err)
        else:
            # Build input dictionary
            input_data = {
                "transaction_amount": float(transaction_amount),
                "category": category,
                "previous_issues": int(previous_issues),
                "failed_attempts": int(failed_attempts),
                "delay_days": int(delay_days),
                "unusual_activity": unusual_activity,
                "customer_age": int(customer_age)
            }
            
            with st.spinner("Analyzing risk signals using Random Forest Classifier..."):
                prediction = predict_case(input_data)
                recommendation = get_recommendation(prediction["risk_level"])
                factors = explain_risk(input_data)
                
                # Save to database
                db.save_assessment(
                    case_id=case_id.strip(),
                    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    input_data=input_data,
                    notes=additional_notes,
                    prediction=prediction,
                    recommendation=recommendation,
                    factors=factors
                )
                
            st.success(f"Audit completed. Case {case_id.strip()} saved successfully.")
            st.markdown("---")
            st.markdown("### 📊 Generated Risk Assessment Report")
            
            res_col1, res_col2 = st.columns([1, 2])
            
            with res_col1:
                level = prediction["risk_level"]
                score = prediction["risk_score"]
                
                if level == "Low":
                    color = "#10B981"
                    bg_color = "#DEF7EC"
                    text_color = "#03543F"
                elif level == "Medium":
                    color = "#F59E0B"
                    bg_color = "#FEF3C7"
                    text_color = "#92400E"
                else:
                    color = "#EF4444"
                    bg_color = "#FDE8E8"
                    text_color = "#9B1C1C"
                    
                st.markdown(f"""
                    <div style="background-color: {bg_color}; border: 1px solid {color}; border-radius: 12px; padding: 2.2rem 1.5rem; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.02); margin-bottom: 20px;">
                        <p style="margin: 0; font-size: 0.85rem; text-transform: uppercase; font-weight: 700; color: {text_color}; letter-spacing: 0.05em;">Predicted Classification</p>
                        <h2 style="margin: 10px 0; font-size: 2.3rem; font-weight: 800; color: {text_color}; text-transform: uppercase; letter-spacing: -0.03em;">{level} Risk</h2>
                        <div style="background-color: white; border-radius: 10px; display: inline-block; padding: 8px 24px; border: 1px solid {color};">
                            <span style="font-size: 1.8rem; font-weight: 800; color: #0F172A;">{score:.1f}%</span>
                            <span style="font-size: 0.8rem; color: #64748B; display: block; font-weight: 600;">System Score</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Model Confidence Section
                st.markdown("<p style='font-size: 0.85rem; font-weight: 700; color:#0F172A; margin: 15px 0 10px 0; text-transform:uppercase; letter-spacing:0.05em;'>Model Confidence</p>", unsafe_allow_html=True)
                with st.container(border=True):
                    for k, v in prediction["probabilities"].items():
                        st.progress(v, text=f"{k}: {v*100:.1f}%")
                
            with res_col2:
                # Recommendation Card
                st.markdown("##### 🚀 Recommended Compliance Action")
                rec_bg = "#ECFDF5" if level == "Low" else ("#FFFBEB" if level == "Medium" else "#FEF2F2")
                rec_border = "#A7F3D0" if level == "Low" else ("#FDE68A" if level == "Medium" else "#FCA5A5")
                rec_text_color = "#047857" if level == "Low" else ("#B45309" if level == "Medium" else "#B91C1C")
                
                st.markdown(f"""
                    <div style="background-color: {rec_bg}; border: 1px solid {rec_border}; border-radius: 8px; padding: 15px; margin-bottom: 25px;">
                        <p style="margin: 0; font-size: 0.8rem; font-weight: 700; color: {rec_text_color}; text-transform: uppercase; letter-spacing: 0.05em;">Compliance Directive</p>
                        <p style="margin: 5px 0 0 0; font-size: 1.05rem; font-weight: 600; color: #0F172A;">{recommendation}</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Explanations Card
                st.markdown("##### 🔍 Why Was This Flagged?")
                if not factors:
                    st.markdown("""
                        <div style="background-color: #FFFFFF; border: 1px dashed #E2E8F0; padding: 25px; border-radius: 8px; text-align: center;">
                            <span style="font-size: 1.5rem; display: block; margin-bottom: 5px;">✅</span>
                            <p style="margin: 0; color: #475569; font-size: 0.9rem; font-weight: 500;">No risk factors crossed model warning thresholds.</p>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    for f in factors:
                        sev = f["severity"]
                        text = f["factor"]
                        
                        if sev == "High":
                            color_dot = "#EF4444"
                            bg_dot = "#FEE2E2"
                            text_color = "#991B1B"
                        elif sev == "Medium":
                            color_dot = "#F59E0B"
                            bg_dot = "#FEF3C7"
                            text_color = "#92400E"
                        else:
                            color_dot = "#3B82F6"
                            bg_dot = "#E0F2FE"
                            text_color = "#0369A1"
                            
                        # Format text split on colon for cleaner display
                        title_parts = text.split(":", 1)
                        factor_title = title_parts[0]
                        factor_desc = title_parts[1] if len(title_parts) > 1 else ""
                        
                        st.markdown(f"""
                            <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 15px; border-radius: 8px; margin-bottom: 10px; box-shadow: 0 1px 2px rgba(0,0,0,0.01);">
                                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;">
                                    <span style="font-weight: 700; font-size: 0.95rem; color: #0F172A;">{factor_title}</span>
                                    <span style="background-color: {bg_dot}; color: {text_color}; font-weight: 700; font-size: 0.7rem; padding: 2px 8px; border-radius: 4px; border: 1px solid {color_dot}30; text-transform: uppercase;">
                                        {sev}
                                    </span>
                                </div>
                                <p style="margin: 0; font-size: 0.85rem; color: #64748B; line-height: 1.4;">{factor_desc}</p>
                            </div>
                        """, unsafe_allow_html=True)
                        
    render_footer()


# ----------------- PAGE: RISK HISTORY -----------------
elif page == "Risk History":
    render_premium_header(
        "Risk Audit Log Ledger",
        "Complete record of previously analyzed transactions, with compliance notes and score histories."
    )
    
    # Retrieve all assessments
    records_all = db.get_assessments(sort_by="timestamp_desc")
    
    if not records_all:
        st.info("No assessments found in database. Analyze a transaction to populate history.")
    else:
        df_all = pd.DataFrame(records_all)
        
        # Calculate summary numbers
        total_h = len(df_all)
        low_h = len(df_all[df_all['risk_level'] == 'Low'])
        med_h = len(df_all[df_all['risk_level'] == 'Medium'])
        high_h = len(df_all[df_all['risk_level'] == 'High'])
        
        # KPI Row
        kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
        with kpi_col1:
            render_premium_kpi("Total Assessments", f"{total_h}", "📋", "Total historical ledger", "#3B82F6")
        with kpi_col2:
            render_premium_kpi("High Risk Cases", f"{high_h}", "🔴", "Flagged for manual audit", "#EF4444")
        with kpi_col3:
            render_premium_kpi("Medium Risk Cases", f"{med_h}", "🟡", "Secondary verification needed", "#F59E0B")
        with kpi_col4:
            render_premium_kpi("Low Risk Cases", f"{low_h}", "🟢", "Safe / Auto-processed", "#10B981")
            
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        # Filters Container
        st.markdown("#### 🔍 Filter & Sort Controls")
        with st.container(border=True):
            f_col1, f_col2, f_col3, f_col4 = st.columns([2, 1, 1, 1])
            with f_col1:
                search_query = st.text_input("Search Cases ID / Notes", placeholder="Type Case ID or auditor notes...")
            with f_col2:
                filter_level = st.selectbox("Risk Level", ["All", "Low", "Medium", "High"])
            with f_col3:
                filter_category = st.selectbox("Category", ["All", "Payment", "Transfer", "Withdrawal", "Refund", "Account Setup"])
            with f_col4:
                sort_by = st.selectbox(
                    "Sort Order",
                    ["Newest First", "Oldest First", "Highest Score", "Lowest Score", "Highest Amount", "Lowest Amount"]
                )
                
            sort_query_map = {
                "Newest First": "timestamp_desc",
                "Oldest First": "timestamp_asc",
                "Highest Score": "score_desc",
                "Lowest Score": "score_asc",
                "Highest Amount": "amount_desc",
                "Lowest Amount": "amount_asc"
            }
            
            # Re-query filtered database
            filtered_cases = db.get_assessments(
                search_text=search_query.strip(),
                risk_level=filter_level,
                category=filter_category,
                sort_by=sort_query_map[sort_by]
            )
            
            if search_query or filter_level != "All" or filter_category != "All":
                if st.button("Clear Active Filters", type="secondary"):
                    st.rerun()
                    
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        
        if not filtered_cases:
            st.warning("No cases match the specified filter criteria.")
        else:
            hist_df = pd.DataFrame(filtered_cases)
            
            # Format DataFrame for visual display
            table_df = hist_df[['case_id', 'timestamp', 'category', 'transaction_amount', 'risk_score', 'risk_level', 'recommended_action']].copy()
            table_df.columns = ['Case ID', 'Date & Time', 'Category', 'Amount ($)', 'Score (%)', 'Risk Level', 'Recommendation']
            
            styled_history = style_risk_dataframe(table_df)
            st.dataframe(styled_history, use_container_width=True, hide_index=True)
            
            st.markdown("---")
            
            # Case Detailed viewer dossier
            st.subheader("📋 Case File Dossier Detail Viewer")
            selected_case_id = st.selectbox(
                "Select Case ID to inspect detailed auditor dossier:",
                ["-- Select Case --"] + hist_df['case_id'].tolist()
            )
            
            if selected_case_id != "-- Select Case --":
                case_data = db.get_case_by_id(selected_case_id)
                
                if case_data:
                    factors_list = json.loads(case_data['risk_factors'])
                    
                    with st.container(border=True):
                        detail_col1, detail_col2 = st.columns([1, 2])
                        
                        with detail_col1:
                            level = case_data['risk_level']
                            score = case_data['risk_score']
                            
                            if level == "Low":
                                color = "#10B981"
                                bg_color = "#DEF7EC"
                                text_color = "#03543F"
                            elif level == "Medium":
                                color = "#F59E0B"
                                bg_color = "#FEF3C7"
                                text_color = "#92400E"
                            else:
                                color = "#EF4444"
                                bg_color = "#FDE8E8"
                                text_color = "#9B1C1C"
                                
                            st.markdown(f"""
                                <div style="background-color: {bg_color}; border: 1px solid {color}; border-radius: 12px; padding: 25px; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.02); margin-bottom: 15px;">
                                    <p style="margin: 0; font-size: 0.85rem; text-transform: uppercase; font-weight: 700; color: {text_color};">Risk Level</p>
                                    <h2 style="margin: 5px 0; font-size: 2.1rem; font-weight: 800; color: {text_color}; text-transform: uppercase;">{level}</h2>
                                    <p style="margin: 5px 0 0 0; font-size: 1.5rem; font-weight: 800; color: #1E293B;">{score:.1f}% Score</p>
                                </div>
                            """, unsafe_allow_html=True)
                            
                            st.markdown("##### Metadata Details")
                            st.write(f"📅 **Audit Time**: `{case_data['timestamp']}`")
                            st.write(f"💵 **Transaction Amount**: `${case_data['transaction_amount']:,.2f}`")
                            st.write(f"🏷️ **Category**: `{case_data['category']}`")
                            st.write(f"👤 **Customer Age**: `{case_data['customer_age']} yrs`")
                            st.write(f"⏳ **Settlement Delay**: `{case_data['delay_days']} days`")
                            st.write(f"🛡️ **Failed Attempts**: `{case_data['failed_attempts']}`")
                            st.write(f"⚠️ **Unusual Activity**: `{case_data['unusual_activity']}`")
                            st.write(f"🚨 **Prior Incidents**: `{case_data['previous_issues']}`")
                            
                        with detail_col2:
                            st.markdown("##### 🚀 Recommended Compliance Action")
                            rec_bg = "#ECFDF5" if level == "Low" else ("#FFFBEB" if level == "Medium" else "#FEF2F2")
                            rec_border = "#A7F3D0" if level == "Low" else ("#FDE68A" if level == "Medium" else "#FCA5A5")
                            st.markdown(f"""
                                <div style="background-color: {rec_bg}; border: 1px solid {rec_border}; border-radius: 8px; padding: 15px; margin-bottom: 20px;">
                                    <p style="margin:0; font-size: 1rem; font-weight: 600; color: #0F172A;">{case_data['recommended_action']}</p>
                                </div>
                            """, unsafe_allow_html=True)
                            
                            st.markdown("##### 🔍 Audit Explanations")
                            if not factors_list:
                                st.write("✅ Zero risk flags surpassed the model baseline trigger limits.")
                            else:
                                for f in factors_list:
                                    sev = f["severity"]
                                    text = f["factor"]
                                    if sev == "High":
                                        emoji = "🔴"
                                    elif sev == "Medium":
                                        emoji = "🟡"
                                    else:
                                        emoji = "🔵"
                                    st.markdown(f"{emoji} **{sev}**: {text}")
                                    
                            st.markdown("##### ✍️ Auditor Notes")
                            notes_text = case_data['additional_notes'] if case_data['additional_notes'] else "*No custom auditor notes provided.*"
                            st.markdown(f"""
                                <div style="background-color: #F8FAFC; border-left: 4px solid #64748B; padding: 12px 16px; border-radius: 4px; font-style: italic; border: 1px solid #E2E8F0; border-left: 4px solid #64748B;">
                                    "{notes_text}"
                                </div>
                            """, unsafe_allow_html=True)
                            
    render_footer()


# ----------------- PAGE: ANALYTICS -----------------
elif page == "Analytics":
    render_premium_header(
        "Compliance Analytics Center",
        "Deep-dive statistical distributions, category correlations, and audit logs analysis."
    )
    
    records = db.get_assessments(sort_by="timestamp_desc")
    
    if not records:
        st.info("No records loaded in data engine. Complete a risk assessment to populate the Analytics center.")
    else:
        df = pd.DataFrame(records)
        
        # Calculate real metrics for insights
        total_a = len(df)
        high_ratio = (len(df[df['risk_level'] == 'High']) / total_a) * 100
        
        # Average risk score by category
        cat_avg_scores = df.groupby('category')['risk_score'].mean()
        highest_risk_cat = cat_avg_scores.idxmax()
        highest_risk_val = cat_avg_scores.max()
        
        avg_score = df['risk_score'].mean()
        
        # KPI Row
        col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
        with col_kpi1:
            render_premium_kpi("Overall Average Risk", f"{avg_score:.1f}%", "📊", "Average across all cases", "#6366F1")
        with col_kpi2:
            render_premium_kpi("High Risk Exposure", f"{high_ratio:.1f}%", "🔴", "High-risk cases audit ratio", "#EF4444")
        with col_kpi3:
            render_premium_kpi("Total Active Audit Volume", f"{total_a} Cases", "📋", "Assessments stored in SQLite", "#3B82F6")
            
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        
        # dynamic data-based insights
        st.markdown("##### 💡 Compliance Insights")
        insight_col1, insight_col2 = st.columns(2)
        with insight_col1:
            st.markdown(f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid #EF4444; padding: 15px; border-radius: 8px;">
                    <p style="margin: 0; font-size: 0.78rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em;">High Risk Audit Exposure</p>
                    <p style="margin: 5px 0 0 0; font-size: 0.92rem; font-weight: 500; color: #334155; line-height: 1.4;">
                        High-risk cases represent <strong>{high_ratio:.1f}%</strong> of all audited transactions. This indicates a high concentration of high-exposure items in human review queues.
                    </p>
                </div>
            """, unsafe_allow_html=True)
        with insight_col2:
            st.markdown(f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-left: 4px solid #4F46E5; padding: 15px; border-radius: 8px;">
                    <p style="margin: 0; font-size: 0.78rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em;">Highest Vulnerability Segment</p>
                    <p style="margin: 5px 0 0 0; font-size: 0.92rem; font-weight: 500; color: #334155; line-height: 1.4;">
                        <strong>{highest_risk_cat}</strong> transactions exhibit the highest vulnerability, averaging a <strong>{highest_risk_val:.1f}%</strong> risk score. System parameters should prioritize review for this category.
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        # Visualizations Row 1: Gauge & Distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Average Incident Risk Score</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Average score dial mapped to Low/Medium/High thresholds.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=avg_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                        'bar': {'color': "#4F46E5"},
                        'steps': [
                            {'range': [0, 40], 'color': "#DEF7EC"},
                            {'range': [40, 70], 'color': "#FEF3C7"},
                            {'range': [70, 100], 'color': "#FDE8E8"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 70
                        }
                    }
                ))
                fig_gauge.update_layout(height=240, margin=dict(t=20, b=10, l=30, r=30))
                configure_plotly_theme(fig_gauge)
                st.plotly_chart(fig_gauge, use_container_width=True)
            
        with col2:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Risk Distribution</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Proportion of risk categories audited by RiskGuard AI.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                fig_pie = px.pie(
                    df,
                    names="risk_level",
                    color="risk_level",
                    color_discrete_map={'Low': '#10B981', 'Medium': '#F59E0B', 'High': '#EF4444'},
                    hole=0.6
                )
                fig_pie.update_traces(
                    textinfo='percent', 
                    hoverinfo='label+percent',
                    textfont_size=11,
                    marker=dict(line=dict(color='#FFFFFF', width=2))
                )
                fig_pie.update_layout(height=240, margin=dict(t=20, b=10, l=10, r=10))
                configure_plotly_theme(fig_pie)
                st.plotly_chart(fig_pie, use_container_width=True)
            
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        # Visualizations Row 2: Category bar & Scatter Age
        col3, col4 = st.columns(2)
        
        with col3:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Risk Cases by Product Category</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Categorical distribution showing risk levels across product streams.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                cat_df = df.groupby(['category', 'risk_level']).size().reset_index(name='count')
                fig_cat = px.bar(
                    cat_df,
                    x='category',
                    y='count',
                    color='risk_level',
                    color_discrete_map={'Low': '#10B981', 'Medium': '#F59E0B', 'High': '#EF4444'},
                    barmode='group'
                )
                fig_cat.update_layout(
                    xaxis_title="Category",
                    yaxis_title="Incident Count",
                    height=240,
                    margin=dict(t=20, b=10, l=10, r=10),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(size=9))
                )
                configure_plotly_theme(fig_cat)
                st.plotly_chart(fig_cat, use_container_width=True)
            
        with col4:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Correlation: Customer Age vs. Amount</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Scatter mapping showing value vs age segmented by risk classification.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                fig_scatter = px.scatter(
                    df,
                    x="customer_age",
                    y="transaction_amount",
                    color="risk_level",
                    size="risk_score",
                    color_discrete_map={'Low': '#10B981', 'Medium': '#F59E0B', 'High': '#EF4444'},
                    labels={"customer_age": "Customer Age", "transaction_amount": "Amount ($)"}
                )
                fig_scatter.update_layout(
                    height=240, 
                    margin=dict(t=20, b=10, l=10, r=10),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(size=9))
                )
                configure_plotly_theme(fig_scatter)
                st.plotly_chart(fig_scatter, use_container_width=True)
                
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        # New Visualizations Row 3: High Risk Volume & Daily volume
        col5, col6 = st.columns(2)
        
        with col5:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">High-Risk Transaction Volume ($)</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Total transactional value exposure of cases classified as High Risk.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                high_risk_df = df[df['risk_level'] == 'High']
                if high_risk_df.empty:
                    st.info("No High risk transactions recorded.")
                else:
                    high_vol_df = high_risk_df.groupby('category')['transaction_amount'].sum().reset_index()
                    fig_high_vol = px.bar(
                        high_vol_df,
                        x='category',
                        y='transaction_amount',
                        color_discrete_sequence=['#EF4444']
                    )
                    fig_high_vol.update_layout(
                        xaxis_title="Category",
                        yaxis_title="Total Amount ($)",
                        height=240,
                        margin=dict(t=20, b=10, l=10, r=10)
                    )
                    configure_plotly_theme(fig_high_vol)
                    st.plotly_chart(fig_high_vol, use_container_width=True)
                    
        with col6:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Daily Assessment Volume</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Volume of audits processed daily by the risk classifier.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                df['date'] = pd.to_datetime(df['timestamp']).dt.date
                daily_vol = df.groupby('date').size().reset_index(name='case_count')
                fig_daily_vol = px.line(
                    daily_vol,
                    x='date',
                    y='case_count',
                    markers=True,
                    color_discrete_sequence=['#4F46E5']
                )
                fig_daily_vol.update_layout(
                    xaxis_title="Date",
                    yaxis_title="Audited Count",
                    height=240,
                    margin=dict(t=20, b=10, l=10, r=10)
                )
                configure_plotly_theme(fig_daily_vol)
                st.plotly_chart(fig_daily_vol, use_container_width=True)
                
    render_footer()


# ----------------- PAGE: MODEL PERFORMANCE -----------------
elif page == "Model Performance":
    render_premium_header(
        "Model Performance",
        "Transparent view into the machine learning classification quality, accuracy thresholds, and feature coefficients."
    )
    
    if not metrics:
        st.error("Model performance metrics file missing in models directory.")
    else:
        # KPI Row
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            render_premium_kpi("Model Accuracy", f"{metrics['accuracy'] * 100:.1f}%", "🧠", "Correct classifications", "#3B82F6")
        with m_col2:
            render_premium_kpi("Weighted Precision", f"{metrics['precision'] * 100:.1f}%", "🟢", "Positive predictive value", "#10B981")
        with m_col3:
            render_premium_kpi("Weighted Recall", f"{metrics['recall'] * 100:.1f}%", "🟡", "True positive sensitivity", "#F59E0B")
        with m_col4:
            render_premium_kpi("F1 Score Score", f"{metrics['f1_score'] * 100:.1f}%", "📊", "Harmonic classification mean", "#6366F1")
            
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        perf_col1, perf_col2 = st.columns(2)
        
        with perf_col1:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Confusion Matrix</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Predicted vs actual target alignments across evaluation sets.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                classes = metrics["classes"]
                cm = metrics["confusion_matrix"]
                
                fig_cm = px.imshow(
                    cm,
                    x=classes,
                    y=classes,
                    labels=dict(x="Predicted Risk Level", y="Actual Risk Level", color="Case Count"),
                    color_continuous_scale="Purples",
                    text_auto=True
                )
                fig_cm.update_layout(
                    height=300,
                    margin=dict(t=20, b=10, l=10, r=10)
                )
                configure_plotly_theme(fig_cm)
                st.plotly_chart(fig_cm, use_container_width=True)
            
        with perf_col2:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Feature Importance</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Weights representing feature influence on Random Forest splits.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                importances = metrics["feature_importances"]
                imp_df = pd.DataFrame({
                    "Feature": list(importances.keys()),
                    "Importance": list(importances.values())
                }).sort_values(by="Importance", ascending=True)
                
                imp_df["Feature"] = imp_df["Feature"].map(lambda x: x.replace("_", " ").title())
                
                fig_imp = px.bar(
                    imp_df,
                    x="Importance",
                    y="Feature",
                    orientation='h',
                    color="Importance",
                    color_continuous_scale="Viridis"
                )
                fig_imp.update_layout(
                    xaxis_title="Relative Influence",
                    yaxis_title="",
                    height=300,
                    margin=dict(t=20, b=10, l=10, r=10)
                )
                configure_plotly_theme(fig_imp)
                st.plotly_chart(fig_imp, use_container_width=True)
                
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        # Row 2: Class distribution & metadata spec grid
        col_dist, col_spec = st.columns(2)
        
        with col_dist:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Training Class Distribution</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Target balance of risk classes in the synthetic training set.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                dataset_path = os.path.join(os.path.dirname(__file__), "data", "risk_dataset.csv")
                if os.path.exists(dataset_path):
                    train_df = pd.read_csv(dataset_path)
                    class_counts = train_df['risk_level'].value_counts().reset_index()
                    class_counts.columns = ['Risk Level', 'Cases Count']
                    
                    fig_class_dist = px.bar(
                        class_counts,
                        x='Risk Level',
                        y='Cases Count',
                        color='Risk Level',
                        color_discrete_map={'Low': '#10B981', 'Medium': '#F59E0B', 'High': '#EF4444'}
                    )
                    fig_class_dist.update_layout(
                        xaxis_title="Risk Level",
                        yaxis_title="Record Count",
                        height=220,
                        margin=dict(t=20, b=10, l=10, r=10),
                        showlegend=False
                    )
                    configure_plotly_theme(fig_class_dist)
                    st.plotly_chart(fig_class_dist, use_container_width=True)
                else:
                    st.info("Training dataset CSV file missing.")
                    
        with col_spec:
            st.markdown("""
                <div style="background-color: #FFFFFF; border-radius: 12px; padding: 1.25rem 1.5rem 0.5rem 1.5rem; border: 1px solid #E2E8F0; border-bottom: none; border-bottom-left-radius: 0; border-bottom-right-radius: 0;">
                    <h3 style="margin: 0; font-size: 1.1rem; font-weight: 700; color: #0F172A;">Model Specifications</h3>
                    <p style="margin: 2px 0 0 0; font-size: 0.8rem; color: #64748B;">Technical parameters and metrics for model monitoring.</p>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container(border=True):
                st.markdown("""
                    <div style="padding: 10px 0;">
                        <table style="width: 100%; border-collapse: collapse; font-size: 0.88rem;">
                            <tr style="border-bottom: 1px solid #F1F5F9; height: 35px;">
                                <td style="font-weight: 600; color: #64748B; width: 45%;">Model Status</td>
                                <td style="font-weight: 700; color: #047857;"><span style="color:#10B981;">●</span> Operational</td>
                            </tr>
                            <tr style="border-bottom: 1px solid #F1F5F9; height: 35px;">
                                <td style="font-weight: 600; color: #64748B;">Algorithm Type</td>
                                <td style="font-weight: 600; color: #0F172A;">Random Forest Classifier</td>
                            </tr>
                            <tr style="border-bottom: 1px solid #F1F5F9; height: 35px;">
                                <td style="font-weight: 600; color: #64748B;">Estimator Trees</td>
                                <td style="font-weight: 600; color: #0F172A;">100 Trees (max_depth=12)</td>
                            </tr>
                            <tr style="border-bottom: 1px solid #F1F5F9; height: 35px;">
                                <td style="font-weight: 600; color: #64748B;">Training Size</td>
                                <td style="font-weight: 600; color: #0F172A;">1,000 cases (80% fit, 20% test)</td>
                            </tr>
                            <tr style="height: 35px;">
                                <td style="font-weight: 600; color: #64748B;">Preprocessing Type</td>
                                <td style="font-weight: 600; color: #0F172A;">StandardScaler + OneHotEncoder</td>
                            </tr>
                        </table>
                    </div>
                """, unsafe_allow_html=True)
                
    render_footer()


# ----------------- PAGE: ABOUT -----------------
elif page == "About":
    render_premium_header(
        "About RiskGuard AI",
        "Background context, decision workflow, and prototype specifications."
    )
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("""
            ### What is RiskGuard AI?
            
            RiskGuard AI is a decision support application engineered for **AI-assisted risk management and transaction auditing**. 
            By processing transaction parameters (amount, category, previous dispute records, age profile, and session markers), 
            the system leverages a Random Forest classifier to output a continuous risk score, level, and auditor directive.
            
            #### 💡 Core Capabilities
            *   **AI-Powered Risk Scoring**: Real-time evaluation of transaction anomalies.
            *   **Granular Explanations**: Extracts key risk drivers based on user features.
            *   **Structured Audit Ledger**: Saves audits locally in SQLite to establish tracking.
            *   **Compliance Directives**: Recommends human auditor steps based on predictions.
            
            ---
            
            ### ⚠️ Demonstration Disclaimer
            > [!IMPORTANT]
            > **Prototype Notice**
            > This prototype uses a synthetic demo dataset. The classification parameters and outputs are mock representations. 
            > It should **NOT** be treated as a production-grade system or used for live KYC/AML check routines.
        """)
        
    with col2:
        st.markdown("### 📋 Risk Audit Flowchart")
        # Visual HTML flow diagram
        st.markdown("""
            <div style="display: flex; flex-direction: column; align-items: center; gap: 8px; margin: 10px 0; background-color: #FFFFFF; padding: 20px; border-radius: 12px; border: 1px solid #E2E8F0; box-shadow: 0 1px 3px rgba(0,0,0,0.01);">
                <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 8px 16px; border-radius: 6px; font-weight: 600; color: #0F172A; text-align: center; width: 220px; font-size: 0.85rem;">📥 Transaction Input</div>
                <div style="color: #94A3B8; font-size: 0.9rem;">↓</div>
                <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 8px 16px; border-radius: 6px; font-weight: 600; color: #0F172A; text-align: center; width: 220px; font-size: 0.85rem;">⚙️ Preprocessing Pipeline</div>
                <div style="color: #94A3B8; font-size: 0.9rem;">↓</div>
                <div style="background-color: #4F46E5; border: 1px solid #4338CA; padding: 8px 16px; border-radius: 6px; font-weight: 700; color: #FFFFFF; text-align: center; width: 220px; font-size: 0.85rem;">🧠 Random Forest model</div>
                <div style="color: #94A3B8; font-size: 0.9rem;">↓</div>
                <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 8px 16px; border-radius: 6px; font-weight: 600; color: #0F172A; text-align: center; width: 220px; font-size: 0.85rem;">📈 Risk Level & Score</div>
                <div style="color: #94A3B8; font-size: 0.9rem;">↓</div>
                <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 8px 16px; border-radius: 6px; font-weight: 600; color: #0F172A; text-align: center; width: 220px; font-size: 0.85rem;">🔍 Explained Risk Drivers</div>
                <div style="color: #94A3B8; font-size: 0.9rem;">↓</div>
                <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; padding: 8px 16px; border-radius: 6px; font-weight: 600; color: #0F172A; text-align: center; width: 220px; font-size: 0.85rem;">🚀 Action Directive</div>
                <div style="color: #94A3B8; font-size: 0.9rem;">↓</div>
                <div style="background-color: #0F172A; border: 1px solid #020617; padding: 8px 16px; border-radius: 6px; font-weight: 700; color: #FFFFFF; text-align: center; width: 220px; font-size: 0.85rem;">💾 Audit Database (SQLite)</div>
            </div>
        """, unsafe_allow_html=True)
        
    render_footer()
