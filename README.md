# 🚗 Vendor Approval AI System for Ride-Hailing Apps

An AI-powered system that predicts delays and identifies inefficiencies in vendor (driver) approval workflows for ride-hailing applications like Careem.

## 📋 Overview

This system analyzes the vendor approval process, which includes:
- Document verification (driver's license, vehicle registration, insurance)
- Background check processing
- Regional compliance requirements
- Approval/rejection workflows

**Key Features:**
- 🔮 **Delay Prediction**: ML models predict approval delays with 93% accuracy
- ⚠️ **Inefficiency Detection**: Automated identification of bottlenecks and process issues
- 📊 **Analytics Dashboard**: Interactive visualizations and insights
- 💡 **Recommendations**: Actionable suggestions to optimize workflows

## 🗂️ Dataset

**File**: `vendor_approval_data.csv`

**Description**: Synthetic dataset containing 1,500 vendor approval applications across 8 cities in the Middle East region.

**Key Columns**:
- `vendor_id`: Unique vendor identifier
- `submission_timestamp`: Application submission time
- `city`, `country`: Geographic information
- `*_status`: Document verification statuses (verified, pending, rejected, missing)
- `*_processing_hours`: Processing time for each document type
- `total_processing_hours`: Total time from submission to completion
- `approval_status`: Final outcome (approved, rejected, pending)
- `is_delayed`: Binary flag for applications taking >72 hours
- `resubmission_count`: Number of document resubmissions required

**Dataset Characteristics**:
- 1,500 vendor applications
- 8 cities across 6 countries
- 90.9% delayed applications (>72 hours)
- 65.8% applications requiring resubmissions
- Average processing time: 141 hours (5.9 days)

## 🚀 How to Run

### Prerequisites

```bash
# Install Python dependencies
pip install -r requirements.txt
```

### Step 1: Generate Dataset (Optional - already generated)

```bash
python generate_vendor_data.py
```

This creates `vendor_approval_data.csv` with synthetic vendor approval data.

### Step 2: Train ML Models (Optional - already trained)

```bash
python train_model.py
```

This trains and saves:
- `delay_classifier.pkl` - Binary classification model (delayed vs not delayed)
- `time_regressor.pkl` - Regression model (predict processing hours)
- `encoders.pkl` - Feature encoders
- `feature_importance.csv` - Feature importance analysis

### Step 3: Launch Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📊 Dashboard Pages

### 1. Overview & Analytics
- Key performance indicators (KPIs)
- Application trends over time
- Regional performance comparison
- Document verification funnel
- Processing time distributions

### 2. Delay Prediction
- Interactive form to input new vendor application details
- Real-time delay risk prediction
- Estimated processing time
- Risk factor analysis
- Actionable recommendations

### 3. Inefficiency Detection
- Automated bottleneck identification
- Document processing analysis
- Regional disparity detection
- Resubmission pattern analysis
- Prioritized recommendations

### 4. Data Explorer
- Interactive data filtering
- Summary statistics
- CSV export functionality

## 🤖 AI System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Data Generation                       │
│              (generate_vendor_data.py)                   │
│  • Synthetic vendor applications                         │
│  • Realistic delays and inefficiencies                   │
│  • Regional variations                                   │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  ML Model Training                       │
│                 (train_model.py)                         │
│  • Random Forest Classifier (delay prediction)          │
│  • Random Forest Regressor (time prediction)            │
│  • Feature engineering & importance analysis             │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              Inefficiency Detection                      │
│            (inefficiency_detector.py)                    │
│  • Document bottleneck analysis                          │
│  • Regional disparity detection                          │
│  • Resubmission pattern analysis                         │
│  • Time-based inefficiency detection                     │
│  • Outlier identification                                │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              Interactive Dashboard                       │
│                    (app.py)                              │
│  • Real-time predictions                                 │
│  • Visual analytics                                      │
│  • Actionable recommendations                            │
└─────────────────────────────────────────────────────────┘
```

## 🔍 Key Findings

### Identified Inefficiencies

1. **Document Bottleneck**: Background checks take 48+ hours on average
2. **Regional Disparity**: Cairo takes 46+ hours longer than Doha
3. **High Resubmission Rate**: 65.8% of applications require resubmissions
4. **Peak Hour Delays**: Applications submitted during business hours take longer

### Model Performance

- **Classification Model**: 93% accuracy in predicting delays
- **Regression Model**: Mean Absolute Error of 24 hours (1 day)
- **Top Predictive Features**:
  1. Resubmission count
  2. Country/City
  3. Submission timing
  4. Missing/rejected document counts

## 💡 Recommendations

1. **Optimize Background Checks**: Allocate more resources or automate parts of the process
2. **Standardize Regional Processes**: Replicate best practices from fastest cities
3. **Upfront Validation**: Implement document validation before submission to reduce resubmissions
4. **Resource Allocation**: Increase staffing during peak submission hours
5. **Automated Alerts**: Set up notifications for applications exceeding 72 hours

## 📦 Project Structure

```
Task 2/
├── generate_vendor_data.py      # Synthetic data generator
├── train_model.py                # ML model training
├── inefficiency_detector.py      # Inefficiency detection engine
├── app.py                        # Streamlit dashboard
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── vendor_approval_data.csv      # Generated dataset
├── delay_classifier.pkl          # Trained classification model
├── time_regressor.pkl            # Trained regression model
├── encoders.pkl                  # Feature encoders
├── feature_importance.csv        # Feature importance analysis
└── model_metadata.json           # Model metadata
```

## 🎯 100-Word Summary

This AI system optimizes vendor approval workflows for ride-hailing apps by predicting delays and identifying inefficiencies. Using a synthetic dataset of 1,500 driver applications across 8 Middle Eastern cities, we trained Random Forest models achieving 93% accuracy in delay prediction. The system detects bottlenecks (background checks averaging 48+ hours), regional disparities (Cairo 46h slower than Doha), and high resubmission rates (65.8%). An interactive Streamlit dashboard provides real-time predictions, visual analytics, and actionable recommendations. Key improvements include optimizing background checks, standardizing regional processes, and implementing upfront document validation to reduce the average 141-hour processing time.

## 🔗 Links

- **Dataset**: `vendor_approval_data.csv` (included in project)
- **Dashboard**: Run locally with `streamlit run app.py`
- **Source Code**: All files included in `Task 2/` directory

## 🛠️ Technologies Used

- **Python 3.x**
- **Pandas & NumPy**: Data manipulation
- **Scikit-learn**: Machine learning models
- **Streamlit**: Interactive dashboard
- **Plotly**: Data visualizations
- **Joblib**: Model serialization

---

**Built for**: Vendor Approval Optimization Challenge  
**Time Investment**: ~60 minutes  
**Tools Used**: Free and open-source only
# aichallenge
# aichallenge
