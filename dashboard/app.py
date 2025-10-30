import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# --- 2. Build Robust File Paths ---
# Get the directory of the current script (dashboard/app.py)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Get the project root directory (one level up)
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Define the absolute paths to your files
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed', 'final_customer_data.csv')
RETENTION_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed', 'cohort_retention.csv')
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'churn_model.pkl')
SCALER_PATH = os.path.join(PROJECT_ROOT, 'models', 'churn_scaler.pkl')


# --- 3. Helper Functions ---
@st.cache_data
def load_data():
    """Loads all the processed data files."""
    try:
        # Use the absolute DATA_PATH
        final_data = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        st.error(f"Error: `final_customer_data.csv` not found at {DATA_PATH}. Please run Notebook 04.")
        return None, None
    
    try:
        # Use the absolute RETENTION_PATH
        retention_matrix = pd.read_csv(RETENTION_PATH, index_col='CohortMonth')
    except FileNotFoundError:
        st.error(f"Error: `cohort_retention.csv` not found at {RETENTION_PATH}. Please run Notebook 03.")
        return final_data, None
        
    return final_data, retention_matrix

@st.cache_resource
def load_model():
    """Loads the saved churn model and scaler."""
    try:
        # Use the absolute MODEL_PATH and SCALER_PATH
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except FileNotFoundError:
        st.error(f"Error: Model files not found at {PROJECT_ROOT}/models/. Please run Notebook 04.")
        return None, None

# --- 4. Load Data & Model ---
df, retention_matrix = load_data()
model, scaler = load_model()

if df is None:
    st.stop()

# --- 5. Main Dashboard UI ---
st.title("📊 Customer Segmentation & Retention Dashboard")
st.markdown("An end-to-end analysis of the Online Retail dataset.")

# --- 6. Create Tabs ---
# (The rest of your tab code remains exactly the same...)
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Main Overview", 
    "👥 Segmentation Analysis", 
    "🔄 Cohort Retention", 
    "🔮 Churn & CLV Prediction"
])

# ==============================================================================
# TAB 1: MAIN OVERVIEW
# ==============================================================================
with tab1:
    st.header("Project Key Performance Indicators (KPIs)")
    
    # Calculate KPIs
    total_customers = df['CustomerID'].nunique()
    total_revenue = df['Monetary'].sum()
    avg_clv = df['CLV_12_Month'].mean()
    # Calculate overall churn rate from our definition (Recency > 90)
    overall_churn_rate = df['is_churned'].mean()

    # Display KPIs in columns
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Total Revenue", f"${total_revenue:,.0f}")
    col3.metric("Avg. 12-Month CLV", f"${avg_clv:,.2f}")
    col4.metric("Overall Churn Rate", f"{overall_churn_rate:.1%}")

    st.markdown("---")
    st.header("Data Preview")
    st.dataframe(df.head())

# ==============================================================================
# TAB 2: SEGMENTATION ANALYSIS
# ==============================================================================
with tab2:
    st.header("K-Means Customer Segments")
    
    # Analyze cluster profiles
    cluster_profile = df.groupby('Cluster')[['Recency', 'Frequency', 'Monetary', 'CLV_12_Month']].mean().reset_index()
    
    st.subheader("Cluster Profiles (Averages)")
    st.dataframe(cluster_profile.style.format({
        'Recency': '{:.0f} days',
        'Frequency': '{:.1f} orders',
        'Monetary': '${:,.2f}',
        'CLV_12_Month': '${:,.2f}'
    }))
    
    col1, col2 = st.columns(2)
    
    # Pie chart of customer distribution
    with col1:
        st.subheader("Segment Distribution")
        fig_pie = px.pie(df, 
                         names='Cluster', 
                         title='Customer Count by Segment',
                         hole=0.3)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Scatter plot of R vs F
    with col2:
        st.subheader("Recency vs. Frequency")
        fig_scatter = px.scatter(df, 
                                 x='Recency', 
                                 y='Frequency', 
                                 color='Cluster',
                                 title='Recency vs. Frequency by Segment',
                                 hover_data=['CustomerID', 'Monetary'])
        st.plotly_chart(fig_scatter, use_container_width=True)


# ==============================================================================
# TAB 3: COHORT RETENTION
# ==============================================================================
with tab3:
    st.header("Monthly Cohort Retention Analysis")
    
    if retention_matrix is not None:
        # Plotly Heatmap
        st.subheader("Retention Heatmap")
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=retention_matrix.values,
            x=retention_matrix.columns,
            y=retention_matrix.index,
            colorscale='BuGn',
            text=retention_matrix.applymap(lambda x: f'{x:.0%}'), # Format as percentage
            texttemplate="%{text}",
            hoverongaps=False
        ))
        fig_heatmap.update_layout(
            title="Percentage of Cohort Retained Over Time",
            xaxis_title="Months Since First Purchase (Cohort Index)",
            yaxis_title="Cohort Month (First Purchase)",
            yaxis_autorange='reversed'
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    else:
        st.warning("Retention data not available.")

# ==============================================================================
# TAB 4: CHURN & CLV PREDICTION
# ==============================================================================
with tab4:
    st.header("Churn Risk & Customer Lifetime Value")
    
    col1, col2 = st.columns(2)
    
    # Histogram of CLV
    with col1:
        st.subheader("12-Month CLV Distribution")
        fig_clv = px.histogram(df[df['CLV_12_Month'] < 1000],  # Filter outliers for a better plot
                               x='CLV_12_Month', 
                               nbins=50,
                               title="CLV Distribution (Capped at $1000)")
        st.plotly_chart(fig_clv, use_container_width=True)

    # Histogram of Churn Probability
    with col2:
        st.subheader("Churn Probability Distribution")
        fig_churn = px.histogram(df, 
                                 x='Churn_Probability', 
                                 nbins=50,
                                 title="Churn Probability Score Distribution")
        st.plotly_chart(fig_churn, use_container_width=True)
    
    st.markdown("---")
    
    # Actionable Churn Watchlist
    st.subheader("🚨 Actionable Churn Watchlist")
    st.markdown("Customers with the highest probability to churn (Top 50).")
    
    churn_watchlist = df[df['is_churned'] == 0].sort_values(by='Churn_Probability', ascending=False)
    st.dataframe(churn_watchlist[['CustomerID', 'Cluster', 'Recency', 'Frequency', 'Monetary', 'CLV_12_Month', 'Churn_Probability']]
                 .head(50)
                 .style.format({'Churn_Probability': '{:.1%}', 'CLV_12_Month': '${:,.2f}'})
                 .background_gradient(cmap='Reds', subset=['Churn_Probability'])
                )