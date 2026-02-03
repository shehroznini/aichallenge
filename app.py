"""
Vendor Approval AI System - Streamlit Dashboard
Interactive dashboard for delay prediction and inefficiency detection
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from datetime import datetime, timedelta
import json
from inefficiency_detector import InefficiencyDetector, analyze_inefficiencies

# Page configuration
st.set_page_config(
    page_title="Vendor Approval AI System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
    }
    .recommendation-box {
        background-color: #e8f4f8;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 10px 0;
    }
    .inefficiency-box {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #ffc107;
        margin: 10px 0;
    }
    .critical-box {
        background-color: #f8d7da;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #dc3545;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and data
@st.cache_resource
def load_models():
    """Load trained ML models"""
    try:
        clf = joblib.load('delay_classifier.pkl')
        reg = joblib.load('time_regressor.pkl')
        encoders = joblib.load('encoders.pkl')
        return clf, reg, encoders
    except:
        return None, None, None

@st.cache_data
def load_data():
    """Load vendor approval data"""
    try:
        df = pd.read_csv('vendor_approval_data.csv')
        df['submission_timestamp'] = pd.to_datetime(df['submission_timestamp'])
        if 'completion_timestamp' in df.columns:
            df['completion_timestamp'] = pd.to_datetime(df['completion_timestamp'])
        return df
    except:
        return None

def main():
    """Main dashboard application"""
    
    # Sidebar
    st.sidebar.title("🚗 Vendor Approval AI")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        ["📊 Overview & Analytics", "🔮 Delay Prediction", "⚠️ Inefficiency Detection", "📁 Data Explorer"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### About
    This AI system analyzes vendor approval workflows for ride-hailing apps, 
    predicting delays and identifying inefficiencies.
    
    **Features:**
    - Real-time delay prediction
    - Bottleneck identification
    - Regional performance analysis
    - Actionable recommendations
    """)
    
    # Load data
    df = load_data()
    
    if df is None:
        st.error("⚠️ Data file not found. Please run `generate_vendor_data.py` first.")
        return
    
    # Route to selected page
    if page == "📊 Overview & Analytics":
        show_overview(df)
    elif page == "🔮 Delay Prediction":
        show_prediction(df)
    elif page == "⚠️ Inefficiency Detection":
        show_inefficiencies(df)
    elif page == "📁 Data Explorer":
        show_data_explorer(df)

def show_overview(df):
    """Overview and analytics page"""
    
    st.title("📊 Vendor Approval Overview & Analytics")
    st.markdown("Real-time insights into vendor approval workflow performance")
    
    # Key Metrics
    st.markdown("### 📈 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_vendors = len(df)
        st.metric("Total Applications", f"{total_vendors:,}")
    
    with col2:
        approval_rate = (df['approval_status'] == 'approved').sum() / len(df) * 100
        st.metric("Approval Rate", f"{approval_rate:.1f}%")
    
    with col3:
        avg_processing_time = df['total_processing_hours'].mean()
        st.metric("Avg Processing Time", f"{avg_processing_time:.1f}h", 
                 delta=f"{avg_processing_time/24:.1f} days")
    
    with col4:
        delayed_rate = df['is_delayed'].sum() / len(df) * 100
        st.metric("Delayed Applications", f"{delayed_rate:.1f}%", 
                 delta=f"{df['is_delayed'].sum()} apps", delta_color="inverse")
    
    st.markdown("---")
    
    # Time series analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📅 Application Trends Over Time")
        
        # Group by date
        df_daily = df.groupby(df['submission_timestamp'].dt.date).size().reset_index()
        df_daily.columns = ['Date', 'Applications']
        
        fig = px.line(df_daily, x='Date', y='Applications', 
                     title='Daily Application Submissions',
                     labels={'Applications': 'Number of Applications'})
        fig.update_traces(line_color='#1f77b4', line_width=2)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### ✅ Approval Status Distribution")
        
        status_counts = df['approval_status'].value_counts()
        
        fig = px.pie(values=status_counts.values, names=status_counts.index,
                    title='Application Status Breakdown',
                    color_discrete_sequence=px.colors.qualitative.Set3)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    # Regional analysis
    st.markdown("### 🌍 Regional Performance Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Processing time by city
        city_stats = df.groupby('city').agg({
            'total_processing_hours': 'mean',
            'is_delayed': 'mean'
        }).round(2)
        city_stats.columns = ['Avg Processing Hours', 'Delay Rate']
        city_stats = city_stats.sort_values('Avg Processing Hours', ascending=False)
        
        fig = px.bar(city_stats, x=city_stats.index, y='Avg Processing Hours',
                    title='Average Processing Time by City',
                    labels={'x': 'City', 'Avg Processing Hours': 'Hours'},
                    color='Avg Processing Hours',
                    color_continuous_scale='RdYlGn_r')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Delay rate by city
        fig = px.bar(city_stats, x=city_stats.index, y='Delay Rate',
                    title='Delay Rate by City',
                    labels={'x': 'City', 'Delay Rate': 'Delay Rate (%)'},
                    color='Delay Rate',
                    color_continuous_scale='Reds')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Document verification funnel
    st.markdown("### 📄 Document Verification Funnel")
    
    doc_types = ['drivers_license', 'vehicle_registration', 'insurance', 'background_check']
    doc_names = ['Driver License', 'Vehicle Registration', 'Insurance', 'Background Check']
    
    verified_counts = []
    for doc in doc_types:
        verified_counts.append((df[f'{doc}_status'] == 'verified').sum())
    
    fig = go.Figure(go.Funnel(
        y=doc_names,
        x=verified_counts,
        textinfo="value+percent initial",
        marker={"color": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]}
    ))
    fig.update_layout(title='Document Verification Success Rate', height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Processing time distribution
    st.markdown("### ⏱️ Processing Time Distribution")
    
    fig = px.histogram(df, x='total_processing_hours', nbins=50,
                      title='Distribution of Total Processing Times',
                      labels={'total_processing_hours': 'Processing Time (hours)', 'count': 'Number of Applications'},
                      color_discrete_sequence=['#1f77b4'])
    fig.add_vline(x=72, line_dash="dash", line_color="red", 
                 annotation_text="72h Delay Threshold", annotation_position="top")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

def show_prediction(df):
    """Delay prediction page"""
    
    st.title("🔮 Vendor Approval Delay Prediction")
    st.markdown("Predict processing time and delay risk for new vendor applications")
    
    # Load models
    clf, reg, encoders = load_models()
    
    if clf is None:
        st.error("⚠️ Models not found. Please run `train_model.py` first.")
        return
    
    st.markdown("### 📝 Enter Application Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        city = st.selectbox("City", df['city'].unique())
        submission_hour = st.slider("Submission Hour (0-23)", 0, 23, 12)
        submission_month = st.slider("Submission Month", 1, 12, datetime.now().month)
    
    with col2:
        submission_day = st.slider("Submission Day", 1, 31, datetime.now().day)
        submission_dayofweek = st.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 0)
        is_peak_hour = st.checkbox("Peak Hour Submission (9-17)", value=True)
    
    with col3:
        resubmission_count = st.number_input("Expected Resubmissions", 0, 5, 0)
        missing_doc_count = st.number_input("Missing Documents", 0, 4, 0)
        rejected_doc_count = st.number_input("Rejected Documents", 0, 4, 0)
    
    st.markdown("### 📋 Document Status")
    
    doc_types = ['drivers_license', 'vehicle_registration', 'insurance', 'background_check']
    doc_names = ['Driver License', 'Vehicle Registration', 'Insurance', 'Background Check']
    
    doc_statuses = {}
    
    cols = st.columns(4)
    for i, (doc, name) in enumerate(zip(doc_types, doc_names)):
        with cols[i]:
            status = st.selectbox(f"{name}", ['verified', 'pending', 'rejected', 'missing'], key=doc)
            doc_statuses[doc] = status
    
    # Predict button
    if st.button("🔮 Predict Delay Risk", type="primary"):
        
        # Prepare features
        country = df[df['city'] == city]['country'].iloc[0]
        
        city_encoded = encoders['city'].transform([city])[0]
        country_encoded = encoders['country'].transform([country])[0]
        
        # Create feature vector
        features = {
            'city_encoded': city_encoded,
            'country_encoded': country_encoded,
            'submission_hour': submission_hour,
            'submission_month': submission_month,
            'submission_day': submission_day,
            'submission_dayofweek': submission_dayofweek,
            'is_peak_hour': int(is_peak_hour),
            'resubmission_count': resubmission_count,
            'missing_doc_count': missing_doc_count,
            'rejected_doc_count': rejected_doc_count,
        }
        
        # Add document status features
        for doc in doc_types:
            status = doc_statuses[doc]
            features[f'{doc}_is_verified'] = int(status == 'verified')
            features[f'{doc}_is_pending'] = int(status == 'pending')
            features[f'{doc}_is_rejected'] = int(status == 'rejected')
            features[f'{doc}_is_missing'] = int(status == 'missing')
        
        # Create DataFrame with correct column order
        X = pd.DataFrame([features])[encoders['feature_columns']]
        
        # Make predictions
        delay_prediction = clf.predict(X)[0]
        delay_probability = clf.predict_proba(X)[0]
        time_prediction = reg.predict(X)[0]
        
        # Display results
        st.markdown("---")
        st.markdown("## 📊 Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if delay_prediction == 1:
                st.error(f"### ⚠️ HIGH DELAY RISK")
                st.metric("Delay Probability", f"{delay_probability[1]*100:.1f}%")
            else:
                st.success(f"### ✅ LOW DELAY RISK")
                st.metric("On-Time Probability", f"{delay_probability[0]*100:.1f}%")
        
        with col2:
            st.metric("Predicted Processing Time", f"{time_prediction:.1f} hours",
                     delta=f"{time_prediction/24:.1f} days")
        
        with col3:
            if time_prediction > 72:
                status = "⚠️ Delayed"
                color = "red"
            elif time_prediction > 48:
                status = "⚡ At Risk"
                color = "orange"
            else:
                status = "✅ On Track"
                color = "green"
            
            st.markdown(f"### {status}")
            st.markdown(f"Expected completion: **{(datetime.now() + timedelta(hours=time_prediction)).strftime('%Y-%m-%d %H:%M')}**")
        
        # Risk factors
        st.markdown("### 🎯 Key Risk Factors")
        
        risk_factors = []
        
        if resubmission_count > 0:
            risk_factors.append(f"⚠️ {resubmission_count} expected resubmission(s) - adds ~{resubmission_count * 48} hours")
        
        if missing_doc_count > 0:
            risk_factors.append(f"⚠️ {missing_doc_count} missing document(s) - requires vendor action")
        
        if rejected_doc_count > 0:
            risk_factors.append(f"⚠️ {rejected_doc_count} rejected document(s) - requires resubmission")
        
        if city in ['Cairo', 'Jeddah', 'Riyadh']:
            risk_factors.append(f"⚠️ {city} has historically longer processing times")
        
        if is_peak_hour:
            risk_factors.append("⚠️ Peak hour submission - may experience delays")
        
        if any(doc_statuses[doc] == 'pending' for doc in doc_types):
            pending_docs = [doc.replace('_', ' ').title() for doc, status in doc_statuses.items() if status == 'pending']
            risk_factors.append(f"⚠️ Pending documents: {', '.join(pending_docs)}")
        
        if risk_factors:
            for factor in risk_factors:
                st.markdown(f"- {factor}")
        else:
            st.success("✅ No major risk factors identified")
        
        # Recommendations
        st.markdown("### 💡 Recommendations")
        
        if delay_prediction == 1:
            st.markdown("""
            - 🔔 Set up automated alerts for this application
            - 👥 Consider priority processing or additional resource allocation
            - 📞 Proactive communication with vendor about expected timeline
            - 🔍 Monitor closely for bottlenecks
            """)
        else:
            st.markdown("""
            - ✅ Standard processing workflow should be sufficient
            - 📊 Continue monitoring through normal channels
            """)

def show_inefficiencies(df):
    """Inefficiency detection page"""
    
    st.title("⚠️ Inefficiency Detection & Analysis")
    st.markdown("Automated detection of bottlenecks and process inefficiencies")
    
    # Run inefficiency detection
    with st.spinner("Analyzing workflow inefficiencies..."):
        report = analyze_inefficiencies(df)
    
    # Summary metrics
    st.markdown("### 📊 Inefficiency Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Issues", report['total_inefficiencies'])
    with col2:
        st.metric("Critical", report['critical_count'], delta_color="inverse")
    with col3:
        st.metric("High Priority", report['high_count'], delta_color="inverse")
    with col4:
        st.metric("Medium Priority", report['medium_count'], delta_color="inverse")
    
    st.markdown("---")
    
    # Display inefficiencies
    st.markdown("### 🔍 Detected Inefficiencies")
    
    for i, ineff in enumerate(report['inefficiencies'], 1):
        if ineff['severity'] == 'Critical':
            box_class = 'critical-box'
            icon = "🚨"
        elif ineff['severity'] == 'High':
            box_class = 'inefficiency-box'
            icon = "⚠️"
        else:
            box_class = 'inefficiency-box'
            icon = "ℹ️"
        
        st.markdown(f"""
        <div class='{box_class}'>
            <h4>{icon} [{ineff['severity']}] {ineff['type']}</h4>
            <p><strong>Description:</strong> {ineff['description']}</p>
            <p><strong>Impact:</strong> {ineff['impact']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Visualizations
    st.markdown("### 📈 Bottleneck Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Document processing times
        doc_types = ['drivers_license', 'vehicle_registration', 'insurance', 'background_check']
        doc_names = ['Driver License', 'Vehicle Reg', 'Insurance', 'Background Check']
        
        avg_times = []
        for doc in doc_types:
            avg_times.append(df[f'{doc}_processing_hours'].mean())
        
        fig = px.bar(x=doc_names, y=avg_times,
                    title='Average Processing Time by Document Type',
                    labels={'x': 'Document Type', 'y': 'Hours'},
                    color=avg_times,
                    color_continuous_scale='Reds')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Resubmission impact
        resubmission_impact = df.groupby('resubmission_count')['total_processing_hours'].mean().reset_index()
        
        fig = px.line(resubmission_impact, x='resubmission_count', y='total_processing_hours',
                     title='Impact of Resubmissions on Processing Time',
                     labels={'resubmission_count': 'Number of Resubmissions', 
                            'total_processing_hours': 'Avg Processing Hours'},
                     markers=True)
        fig.update_traces(line_color='#d62728', line_width=3)
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Regional heatmap
    st.markdown("### 🌍 Regional Performance Heatmap")
    
    regional_stats = df.groupby(['city', 'country']).agg({
        'total_processing_hours': 'mean',
        'is_delayed': 'mean',
        'resubmission_count': 'mean'
    }).round(2).reset_index()
    
    fig = px.scatter(regional_stats, x='total_processing_hours', y='is_delayed',
                    size='resubmission_count', color='city',
                    hover_data=['country'],
                    title='Regional Performance: Processing Time vs Delay Rate',
                    labels={'total_processing_hours': 'Avg Processing Hours',
                           'is_delayed': 'Delay Rate',
                           'resubmission_count': 'Avg Resubmissions'})
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Recommendations
    st.markdown("---")
    st.markdown("### 💡 Actionable Recommendations")
    
    for i, rec in enumerate(report['recommendations'], 1):
        priority_colors = {
            'Critical': '#dc3545',
            'High': '#ffc107',
            'Medium': '#17a2b8',
            'Low': '#28a745'
        }
        
        color = priority_colors.get(rec['priority'], '#6c757d')
        
        st.markdown(f"""
        <div class='recommendation-box'>
            <h4 style='color: {color};'>#{i} [{rec['priority']}] {rec['category']}</h4>
            <p><strong>Action:</strong> {rec['recommendation']}</p>
            <p><strong>Expected Impact:</strong> {rec['expected_impact']}</p>
        </div>
        """, unsafe_allow_html=True)

def show_data_explorer(df):
    """Data explorer page"""
    
    st.title("📁 Data Explorer")
    st.markdown("Explore and analyze the vendor approval dataset")
    
    # Filters
    st.markdown("### 🔍 Filters")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        cities = st.multiselect("City", df['city'].unique(), default=df['city'].unique())
    
    with col2:
        statuses = st.multiselect("Approval Status", df['approval_status'].unique(), 
                                  default=df['approval_status'].unique())
    
    with col3:
        delayed_filter = st.selectbox("Delayed", ["All", "Yes", "No"])
    
    with col4:
        min_processing_hours = st.number_input("Min Processing Hours", 0, int(df['total_processing_hours'].max()), 0)
    
    # Apply filters
    filtered_df = df[df['city'].isin(cities) & df['approval_status'].isin(statuses)]
    
    if delayed_filter == "Yes":
        filtered_df = filtered_df[filtered_df['is_delayed'] == True]
    elif delayed_filter == "No":
        filtered_df = filtered_df[filtered_df['is_delayed'] == False]
    
    filtered_df = filtered_df[filtered_df['total_processing_hours'] >= min_processing_hours]
    
    st.markdown(f"### 📊 Showing {len(filtered_df)} of {len(df)} applications")
    
    # Display data
    st.dataframe(filtered_df, use_container_width=True, height=400)
    
    # Download button
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Filtered Data (CSV)",
        data=csv,
        file_name=f"vendor_approval_data_filtered_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )
    
    # Summary statistics
    st.markdown("### 📈 Summary Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Numerical Columns")
        st.dataframe(filtered_df.describe(), use_container_width=True)
    
    with col2:
        st.markdown("#### Categorical Columns")
        categorical_summary = pd.DataFrame({
            'City': filtered_df['city'].value_counts(),
            'Status': filtered_df['approval_status'].value_counts()
        })
        st.dataframe(categorical_summary, use_container_width=True)

if __name__ == "__main__":
    main()
