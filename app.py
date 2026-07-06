"""
Customer Segment Intelligence Dashboard
Retail customer segmentation and marketing strategy dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import os

try:
    from sklearn.exceptions import InconsistentVersionWarning
    import warnings
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except Exception:
    pass

# ============================================================================
# PAGE CONFIG & STYLING
# ============================================================================

st.set_page_config(
    page_title="Customer Segment Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a clean dashboard layout
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        padding: 2rem 1rem;
    }
    
    .stMetric {
        background: linear-gradient(135deg, #f5f7fa 0%, #f9fafb 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #3b82f6;
    }
    
    .hero-title {
        font-size: 3rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
    }
    
    .hero-subtitle {
        font-size: 1.25rem;
        color: #64748b;
        margin-bottom: 1rem;
        font-weight: 500;
    }
    
    .segment-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #f9fafb 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin-bottom: 1rem;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .segment-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .segment-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.875rem;
        margin-bottom: 0.5rem;
    }
    
    .badge-premium {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        color: #92400e;
    }
    
    .badge-digital {
        background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
        color: #082f49;
    }
    
    .badge-variety {
        background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%);
        color: #166534;
    }
    
    .badge-kids {
        background: linear-gradient(135deg, #fce7f3 0%, #fbcfe8 100%);
        color: #831843;
    }
    
    .badge-teen {
        background: linear-gradient(135deg, #f3e8ff 0%, #e9d5ff 100%);
        color: #581c87;
    }
    
    .result-card {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        padding: 2rem;
        border-radius: 16px;
        border-left: 4px solid #0284c7;
        margin-top: 2rem;
    }
    
    .result-segment-name {
        font-size: 2rem;
        font-weight: 700;
        color: #0c4a6e;
        margin-bottom: 0.5rem;
    }
    
    .result-value {
        font-size: 1.1rem;
        color: #475569;
        margin-bottom: 1.5rem;
        line-height: 1.6;
    }
    
    .explanation-box {
        background: #f8fafc;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 3px solid #64748b;
        margin-top: 1rem;
    }
    
    .chart-container {
        background: linear-gradient(135deg, #f5f7fa 0%, #f9fafb 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin-bottom: 1.5rem;
    }
    
    .metric-label {
        color: #64748b;
        font-size: 0.875rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .metric-value {
        color: #0f172a;
        font-size: 1.875rem;
        font-weight: 700;
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# MODEL & DATA LOADING
# ============================================================================

@st.cache_resource
def load_models():
    """Load all trained models from joblib files"""
    try:
        project_path = os.path.dirname(os.path.abspath(__file__))
        
        imputer = joblib.load(os.path.join(project_path, 'imputer.joblib'))
        scaler = joblib.load(os.path.join(project_path, 'scaler.joblib'))
        pca = joblib.load(os.path.join(project_path, 'pca.joblib'))
        kmeans = joblib.load(os.path.join(project_path, 'final_model.joblib'))
        
        return {
            'imputer': imputer,
            'scaler': scaler,
            'pca': pca,
            'kmeans': kmeans
        }
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None

@st.cache_data
def load_segment_profiles():
    """Define segment profiles and business information"""
    return {
        0: {
            'name': 'Digital Browsers with Kids',
            'size': 361,
            'customer_share': 17.9,
            'revenue_share': 6.3,
            'avg_recency': 51.7,
            'badge_class': 'badge-kids',
            'color': '#ec4899',
            'traits': [
                'High deal sensitivity',
                'Young children in household',
                'High web engagement',
                'Lower store preference',
                'Price-conscious'
            ],
            'description': 'Family-oriented customers who actively seek deals and prefer digital engagement.',
            'revenue_importance': 'Mid-tier',
            'strategy': 'Family product subscriptions, simplified reordering, kid-focused content, time-sensitive offers',
            'channels': ['Email', 'Website', 'Mobile App', 'Social Media'],
            'goal': 'Convert online browsing into repeat purchases'
        },
        1: {
            'name': 'Variety Seekers',
            'size': 402,
            'customer_share': 20.0,
            'revenue_share': 3.2,
            'avg_recency': 49.1,
            'badge_class': 'badge-variety',
            'color': '#10b981',
            'traits': [
                'High store preference',
                'Diverse product interests',
                'Multi-channel usage',
                'Lower purchase frequency',
                'Budget-conscious'
            ],
            'description': 'Customers who explore different product categories with mixed channel preferences.',
            'revenue_importance': 'Entry-level',
            'strategy': 'Product discovery newsletters, mix-and-match bundles, cross-category promotions',
            'channels': ['Store', 'Website', 'Email Newsletters'],
            'goal': 'Increase basket size and purchase frequency'
        },
        2: {
            'name': 'Teen-Focused Families',
            'size': 286,
            'customer_share': 14.2,
            'revenue_share': 9.2,
            'avg_recency': 47.9,
            'badge_class': 'badge-teen',
            'color': '#a855f7',
            'traits': [
                'Teenagers in household',
                'High family size',
                'Frequent web visits',
                'Low product diversity',
                'Seasonal purchasing'
            ],
            'description': 'Families with teens who engage with digital channels for specific shopping occasions.',
            'revenue_importance': 'Growth segment',
            'strategy': 'Back-to-school campaigns, teen-focused social media, gamified loyalty, parent-teen bundles',
            'channels': ['Social Media', 'Email', 'Mobile App', 'Seasonal Campaigns'],
            'goal': 'Activate family and teen-related purchase occasions'
        },
        3: {
            'name': 'Premium Catalog Buyers',
            'size': 539,
            'customer_share': 26.8,
            'revenue_share': 53.3,
            'avg_recency': 49.8,
            'badge_class': 'badge-premium',
            'color': '#f59e0b',
            'traits': [
                'High catalog preference',
                'Premium spending',
                'High purchase volume',
                'Low web visits',
                'Loyal customers'
            ],
            'description': 'High-value customers who prefer traditional catalog and direct mail channels.',
            'revenue_importance': 'Premium/VIP Segment',
            'strategy': 'Exclusive printed catalogs, limited-edition launches, dedicated loyalty program, early access offers',
            'channels': ['Catalog', 'Direct Mail', 'VIP Email', 'Phone'],
            'goal': 'Maximize revenue from the highest-value customers'
        },
        4: {
            'name': 'Digital Enthusiasts',
            'size': 424,
            'customer_share': 21.1,
            'revenue_share': 28.0,
            'avg_recency': 46.6,
            'badge_class': 'badge-digital',
            'color': '#3b82f6',
            'traits': [
                'High web intensity',
                'Digital-first behavior',
                'Frequent website visits',
                'Lower store engagement',
                'Tech-savvy'
            ],
            'description': 'Tech-savvy customers who primarily shop online and engage through digital channels.',
            'revenue_importance': 'High-value Segment',
            'strategy': 'Personalized email retargeting, online-only flash sales, social media campaigns, influencer collaborations',
            'channels': ['Email', 'Website', 'Social Media', 'Mobile App'],
            'goal': 'Increase online conversion and repeat purchases'
        }
    }

@st.cache_data
def load_model_comparison():
    """Model comparison metrics"""
    return pd.DataFrame({
        'Model': ['K-Means', 'Agglomerative', 'Gaussian Mixture', 'DBSCAN'],
        'Clusters': [5, 5, 5, 1],
        'Silhouette Score': [0.190, 0.146, 0.104, np.nan],
        'Davies-Bouldin Index': [1.600, 1.932, 3.381, np.nan],
        'Calinski-Harabasz Score': [426.0, 343.8, 246.4, np.nan]
    })

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def engineer_features(customer_data):
    """Engineer features from raw customer input"""
    features = {}
    
    # Calculate derived metrics
    spend_cols = ['Wines', 'Fruits', 'Meat', 'Fish', 'Sweets', 'Gold']
    total_spent = sum([customer_data.get(col, 0) for col in spend_cols])
    
    purchase_cols = ['NumDealsPurchases', 'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases']
    total_purchases = sum([customer_data.get(col, 0) for col in purchase_cols]) + 1e-9
    
    features['TotalSpent'] = total_spent
    features['TotalPurchases'] = total_purchases
    
    # Calculate channel shares
    features['NumDealsPurchases_Share'] = customer_data.get('NumDealsPurchases', 0) / total_purchases
    features['NumWebPurchases_Share'] = customer_data.get('NumWebPurchases', 0) / total_purchases
    features['NumCatalogPurchases_Share'] = customer_data.get('NumCatalogPurchases', 0) / total_purchases
    features['NumStorePurchases_Share'] = customer_data.get('NumStorePurchases', 0) / total_purchases
    
    # Spend diversity (Herfindahl index)
    spend_array = np.array([customer_data.get(col, 0) for col in spend_cols])
    spend_share = spend_array / (total_spent + 1e-9)
    features['SpendDiversity'] = 1 - (spend_share ** 2).sum()
    
    # Web intensity
    features['WebIntensity'] = customer_data.get('NumWebPurchases', 0) + customer_data.get('NumWebVisitsMonth', 0)
    
    # Family structure
    features['Kidhome'] = customer_data.get('Kidhome', 0)
    features['Teenhome'] = customer_data.get('Teenhome', 0)
    features['FamilyDependents'] = customer_data.get('Kidhome', 0) + customer_data.get('Teenhome', 0)
    
    # Other features
    features['IncomeLog'] = np.log1p(max(customer_data.get('Income', 0), 0))
    features['Recency'] = customer_data.get('Recency', 0)
    features['NumWebVisitsMonth'] = customer_data.get('NumWebVisitsMonth', 0)
    
    return features

def prepare_for_prediction(features, models):
    """Prepare features and apply preprocessing pipeline"""
    cluster_features = [
        'IncomeLog', 'Recency', 'NumWebVisitsMonth',
        'NumDealsPurchases_Share', 'NumWebPurchases_Share',
        'NumCatalogPurchases_Share', 'NumStorePurchases_Share',
        'WebIntensity', 'SpendDiversity', 'FamilyDependents'
    ]
    
    # Create feature array
    X = np.array([[features[feat] for feat in cluster_features]])
    
    # Apply preprocessing
    X_imputed = models['imputer'].transform(X)
    X_scaled = models['scaler'].transform(X_imputed)
    X_pca = models['pca'].transform(X_scaled)
    
    return X_pca

def predict_segment(X_pca, models):
    """Predict customer segment"""
    cluster = models['kmeans'].predict(X_pca)[0]
    return cluster

def get_segment_explanation(features, segment_profiles):
    """Generate business-friendly explanation of segment assignment"""
    explanations = []
    
    if features.get('NumCatalogPurchases_Share', 0) > 0.25:
        explanations.append("- Customer strongly prefers catalog purchases and traditional channels")
    
    if features.get('WebIntensity', 0) > 5:
        explanations.append("- Customer is highly engaged with digital and online channels")
    
    if features.get('NumDealsPurchases_Share', 0) > 0.25:
        explanations.append("- Customer actively seeks deals and responds to promotional offers")
    
    if features.get('Kidhome', 0) > 0:
        explanations.append(f"- Family household with {int(features.get('Kidhome', 0))} young child/children at home")
    
    if features.get('Teenhome', 0) > 0:
        explanations.append(f"- Family household with {int(features.get('Teenhome', 0))} teenager(s) at home")
    
    if features.get('TotalSpent', 0) > 1000:
        explanations.append("- Customer demonstrates high spending potential and strong purchasing power")
    
    if features.get('SpendDiversity', 0) > 0.7:
        explanations.append("- Customer purchases across multiple diverse product categories")
    
    if features.get('NumStorePurchases_Share', 0) > 0.35:
        explanations.append("- Customer prefers in-store shopping experiences")
    
    if features.get('Recency', 0) < 30:
        explanations.append("- Recent purchase activity - high engagement customer")
    elif features.get('Recency', 0) > 100:
        explanations.append("- Lower recent activity - potential re-engagement opportunity")
    
    return explanations if explanations else ["Customer data shows mixed engagement patterns"]

# ============================================================================
# PAGE: OVERVIEW DASHBOARD
# ============================================================================

def page_overview():
    """Overview Dashboard - Main KPIs and business metrics"""
    
    st.markdown('<p class="hero-title">Customer Segment Intelligence</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Customer segmentation and marketing analysis for retail teams</p>', unsafe_allow_html=True)
    
    st.markdown("""
    Discover behavioral customer segments, understand purchasing patterns, and activate targeted marketing strategies 
    based on data-driven customer profiles.
    """)
    
    st.divider()
    
    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Customers Analyzed",
            value="2,012",
            delta="100% data coverage"
        )
    
    with col2:
        st.metric(
            label="Segments Identified",
            value="5",
            delta="Behavioral clusters"
        )
    
    with col3:
        st.metric(
            label="Top Segment Revenue",
            value="53.3%",
            delta="Premium Catalog Buyers"
        )
    
    with col4:
        st.metric(
            label="Model Validation AUC",
            value="0.951",
            delta="High-value validation"
        )
    
    st.divider()
    
    # Segment Overview Cards
    st.subheader("Customer Segments Overview")
    
    segments = load_segment_profiles()
    cols = st.columns(5)
    
    segment_order = [3, 4, 1, 0, 2]  # Premium, Digital, Variety, Kids, Teen
    
    for idx, segment_id in enumerate(segment_order):
        with cols[idx]:
            seg = segments[segment_id]
            st.markdown(f"""
            <div class="segment-card">
                <div class="segment-badge {seg['badge_class']}" style="width: 100%;">
                    {seg['name']}
                </div>
                <div style="margin-top: 1rem;">
                    <div class="metric-label">Size</div>
                    <div class="metric-value">{seg['size']}</div>
                    <div class="metric-label" style="margin-top: 0.5rem;">Revenue Share</div>
                    <div class="metric-value">{seg['revenue_share']}%</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    st.divider()
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.subheader("Segment Size Distribution")
        
        segment_names = [segments[i]['name'] for i in segment_order]
        segment_sizes = [segments[i]['size'] for i in segment_order]
        colors = [segments[i]['color'] for i in segment_order]
        
        fig = go.Figure(data=[go.Pie(
            labels=segment_names,
            values=segment_sizes,
            marker=dict(colors=colors, line=dict(color='white', width=2)),
            textposition='auto',
            hovertemplate='<b>%{label}</b><br>Customers: %{value}<br>Share: %{percent}<extra></extra>'
        )])
        fig.update_layout(height=400, showlegend=False, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.subheader("Revenue Contribution by Segment")
        
        revenue_shares = [segments[i]['revenue_share'] for i in segment_order]
        
        fig = go.Figure(data=[go.Bar(
            x=segment_names,
            y=revenue_shares,
            marker=dict(color=colors, line=dict(color='white', width=2)),
            text=[f"{v}%" for v in revenue_shares],
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Revenue Share: %{y}%<extra></extra>'
        )])
        fig.update_layout(
            height=400,
            xaxis_title="Segment",
            yaxis_title="Revenue Share (%)",
            showlegend=False,
            margin=dict(l=0, r=0, t=30, b=0),
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.divider()
    
    # How it works
    st.subheader("How It Works")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        **1. Data Processing**
        
        Customer behavior data is ingested and engineered with RFM and behavioral features.
        """)
    
    with col2:
        st.markdown("""
        **2. AI Segmentation**
        
        Machine learning assigns each customer to one of 5 behavioral segments using K-Means clustering.
        """)
    
    with col3:
        st.markdown("""
        **3. Segment Analysis**
        
        The platform explains segment characteristics and purchasing patterns in business terms.
        """)
    
    with col4:
        st.markdown("""
        **4. Marketing Actions**
        
        Teams receive recommended campaign strategies tailored to each segment's profile.
        """)

# ============================================================================
# PAGE: CUSTOMER SEGMENT ASSIGNMENT
# ============================================================================

def page_segment_assignment():
    """Customer Segment Assignment - Interactive prediction form"""
    
    st.markdown('<p class="hero-title">Customer Segment Assignment</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Enter customer information to discover their behavioral segment and recommended marketing strategy</p>', unsafe_allow_html=True)
    
    st.divider()
    
    models = load_models()
    if not models:
        st.error("Unable to load models. Please ensure model files exist.")
        return
    
    segments = load_segment_profiles()
    
    # Form Layout
    st.subheader("Customer Profile Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Demographics**")
        income = st.number_input("Annual Income ($)", min_value=0, value=50000, step=5000)
        kidhome = st.number_input("Young Children at Home", min_value=0, max_value=3, value=0, step=1)
        teenhome = st.number_input("Teenagers at Home", min_value=0, max_value=3, value=0, step=1)
        recency = st.number_input("Recency (Days Since Last Purchase)", min_value=0, max_value=365, value=60, step=5)
    
    with col2:
        st.markdown("**Product Spending ($)**")
        wines = st.number_input("Wines", min_value=0, value=200, step=50)
        fruits = st.number_input("Fruits", min_value=0, value=100, step=20)
        meat = st.number_input("Meat", min_value=0, value=300, step=50)
        fish = st.number_input("Fish", min_value=0, value=100, step=20)
        sweets = st.number_input("Sweets", min_value=0, value=50, step=10)
        gold = st.number_input("Gold", min_value=0, value=25, step=10)
    
    with col3:
        st.markdown("**Purchase & Engagement**")
        num_web_visits = st.number_input("Web Visits Per Month", min_value=0, max_value=20, value=5, step=1)
        num_deals = st.number_input("Deals Purchases", min_value=0, max_value=15, value=2, step=1)
        num_web = st.number_input("Web Purchases", min_value=0, max_value=30, value=5, step=1)
        num_catalog = st.number_input("Catalog Purchases", min_value=0, max_value=30, value=3, step=1)
        num_store = st.number_input("Store Purchases", min_value=0, max_value=30, value=5, step=1)
    
    st.divider()
    
    # Assign button
    if st.button("Assign Customer Segment", use_container_width=True, type="primary"):
        
        # Prepare customer data
        customer_data = {
            'Income': income,
            'Kidhome': kidhome,
            'Teenhome': teenhome,
            'Recency': recency,
            'Wines': wines,
            'Fruits': fruits,
            'Meat': meat,
            'Fish': fish,
            'Sweets': sweets,
            'Gold': gold,
            'NumWebVisitsMonth': num_web_visits,
            'NumDealsPurchases': num_deals,
            'NumWebPurchases': num_web,
            'NumCatalogPurchases': num_catalog,
            'NumStorePurchases': num_store
        }
        
        # Engineer features
        features = engineer_features(customer_data)
        
        # Prepare for prediction
        X_pca = prepare_for_prediction(features, models)
        
        # Predict segment
        cluster_id = predict_segment(X_pca, models)
        segment = segments[cluster_id]
        
        # Display Result
        st.markdown(f"""
        <div class="result-card">
            <div class="segment-badge {segment['badge_class']}" style="width: auto;">
                {segment['name']}
            </div>
            <div class="result-segment-name">{segment['name']}</div>
            <div class="result-value">
                <b>Business Value:</b> {segment['revenue_importance']} Segment<br>
                <b>Segment Size:</b> {segment['size']:,} customers ({segment['customer_share']}% of base)<br>
                <b>Revenue Contribution:</b> {segment['revenue_share']}% of total revenue
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Segment Details
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Segment Characteristics")
            st.markdown(f"""
            **Segment Profile:** {segment['description']}
            
            **Key Behavioral Traits:**
            """)
            for trait in segment['traits']:
                st.markdown(f"- {trait}")
        
        with col2:
            st.subheader("Why This Segment?")
            explanations = get_segment_explanation(features, segments)
            for explanation in explanations:
                st.markdown(explanation)
        
        st.divider()
        
        # Recommended Action
        st.subheader("Recommended Marketing Action")
        
        action_cols = st.columns(2)
        
        with action_cols[0]:
            st.markdown(f"""
            **Campaign Strategy:**
            
            {segment['strategy']}
            """)
        
        with action_cols[1]:
            st.markdown(f"""
            **Recommended Channels:**
            
            {', '.join(segment['channels'])}
            
            **Primary Goal:**
            
            {segment['goal']}
            """)
        
        st.divider()
        
        # Feature Summary
        st.subheader("Customer Feature Summary")
        
        feature_summary = pd.DataFrame({
            'Metric': [
                'Total Spent',
                'Total Purchases',
                'Deal Share',
                'Web Share',
                'Catalog Share',
                'Store Share',
                'Spend Diversity',
                'Web Intensity',
                'Family Dependents',
                'Income (Log)',
                'Recency'
            ],
            'Value': [
                f"${features['TotalSpent']:.2f}",
                f"{features['TotalPurchases']:.1f}",
                f"{features['NumDealsPurchases_Share']:.1%}",
                f"{features['NumWebPurchases_Share']:.1%}",
                f"{features['NumCatalogPurchases_Share']:.1%}",
                f"{features['NumStorePurchases_Share']:.1%}",
                f"{features['SpendDiversity']:.3f}",
                f"{features['WebIntensity']:.1f}",
                f"{features['FamilyDependents']:.0f}",
                f"{features['IncomeLog']:.2f}",
                f"{features['Recency']} days"
            ]
        })
        
        st.dataframe(feature_summary, use_container_width=True, hide_index=True)

# ============================================================================
# PAGE: MODEL QUALITY & MARKETING STRATEGY
# ============================================================================

def page_model_quality():
    """Model Quality & Marketing Strategy"""
    
    st.markdown('<p class="hero-title">Model Performance & Marketing Strategy</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Clustering validation metrics and actionable marketing strategies for each segment</p>', unsafe_allow_html=True)
    
    st.divider()
    
    # Model Comparison
    st.subheader("Clustering Model Comparison")
    
    comparison_df = load_model_comparison()
    
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Model Performance Metrics**")
        display_df = comparison_df.copy()
        display_df['Silhouette Score'] = display_df['Silhouette Score'].fillna(np.nan).apply(
            lambda x: f"{x:.3f}" if pd.notna(x) else "N/A"
        )
        display_df['Davies-Bouldin Index'] = display_df['Davies-Bouldin Index'].fillna(np.nan).apply(
            lambda x: f"{x:.3f}" if pd.notna(x) else "N/A"
        )
        display_df['Calinski-Harabasz Score'] = display_df['Calinski-Harabasz Score'].fillna(np.nan).apply(
            lambda x: f"{x:.1f}" if pd.notna(x) else "N/A"
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    with col2:
        st.markdown("**Why K-Means?**")
        st.markdown("""
        **K-Means was selected as the optimal model because:**
        
        - Achieved highest Silhouette Score (0.190)
        - Best Davies-Bouldin Index (1.600)
        - Highest Calinski-Harabasz Score (426.0)
        - Produces highly interpretable clusters
        - Efficient for real-time segment assignment
        - Strong business alignment
        
        **Clustering Validation:**
        
        Unsupervised learning has no ground truth labels, so validation uses internal metrics:
        
        - **Silhouette Score**: Measures how similar points are to own cluster vs. other clusters
        - **Davies-Bouldin Index**: Lower values indicate better separation
        - **Calinski-Harabasz Score**: Higher values indicate better defined clusters
        """)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.divider()
    
    # Business Validation
    st.subheader("Business Validation Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **High-Value Customer Prediction Model:**
        
        A logistic regression model was trained to predict high-value customers based on behavior.
        """)
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Global Model AUC", "0.951", "Baseline")
        with col_b:
            st.metric("With Segments AUC", "0.951", "No degradation")
    
    with col2:
        st.markdown("""
        **Interpretation:**
        
        - Adding cluster membership did not improve the AUC
        
        - Clustering features already capture spending patterns
        
        - Segments are internally consistent
        
        - Supports the business relevance of the segments
        """)
    
    st.divider()
    
    # Marketing Strategies
    st.subheader("Marketing Strategy by Segment")
    
    segments = load_segment_profiles()
    
    # Order: Premium, Digital, Variety, Kids, Teen
    segment_order = [3, 4, 1, 0, 2]
    
    for segment_id in segment_order:
        seg = segments[segment_id]
        
        with st.container():
            st.markdown(f"""
            <div class="segment-card">
                <div class="segment-badge {seg['badge_class']}" style="width: auto;">
                    {seg['name']}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"""
                **Business Goal**
                
                {seg['goal']}
                """)
            
            with col2:
                st.markdown(f"""
                **Recommended Strategy**
                
                {seg['strategy']}
                """)
            
            with col3:
                st.markdown(f"""
                **Marketing Channels**
                
                {', '.join(seg['channels'])}
                """)
            
            st.divider()

# ============================================================================
# PAGE ROUTING & NAVIGATION
# ============================================================================

def main():
    """Main app with page routing"""
    
    # Sidebar Navigation
    with st.sidebar:
        st.markdown("""
        <div style="padding: 1rem 0;">
            <p style="font-size: 1.5rem; font-weight: 700; color: #0f172a;">Customer Segment<br>Intelligence</p>
            <p style="color: #64748b; font-size: 0.875rem;">Retail Marketing Platform</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        page = st.radio(
            "Navigation",
            ["Overview Dashboard", "Segment Assignment", "Model & Strategy"],
            label_visibility="collapsed",
            key="page_nav"
        )
        
        st.divider()
        
        st.markdown("### Platform Info")
        st.markdown("""
        **Dataset:** 2,012 customers
        
        **Segments:** 5 clusters
        
        **Algorithm:** K-Means
        
        **Validation AUC:** 0.951
        
        **Last Updated:** June 2026
        """)
        
        st.divider()
        
        st.markdown("""
        <p style="font-size: 0.75rem; color: #94a3b8; text-align: center;">
        2026 Customer Segment Intelligence
        </p>
        """, unsafe_allow_html=True)
    
    # Page Routing
    if page == "Overview Dashboard":
        page_overview()
    elif page == "Segment Assignment":
        page_segment_assignment()
    else:  # Model & Strategy
        page_model_quality()

if __name__ == "__main__":
    main()
