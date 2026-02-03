"""
Train ML Model for Vendor Approval Delay Prediction
Predicts whether a vendor application will be delayed (>72 hours)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error, r2_score
import joblib
import json

# Set random seed
np.random.seed(42)

def load_and_prepare_data(filepath='vendor_approval_data.csv'):
    """Load and prepare data for modeling"""
    
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    print(f"Loaded {len(df)} vendor applications")
    
    return df

def engineer_features(df):
    """Create features for ML model"""
    
    print("\nEngineering features...")
    
    # Create a copy for feature engineering
    df_features = df.copy()
    
    # Encode categorical variables
    le_city = LabelEncoder()
    le_country = LabelEncoder()
    
    df_features['city_encoded'] = le_city.fit_transform(df_features['city'])
    df_features['country_encoded'] = le_country.fit_transform(df_features['country'])
    
    # Time-based features
    df_features['submission_timestamp'] = pd.to_datetime(df_features['submission_timestamp'])
    df_features['submission_month'] = df_features['submission_timestamp'].dt.month
    df_features['submission_day'] = df_features['submission_timestamp'].dt.day
    df_features['submission_dayofweek'] = df_features['submission_timestamp'].dt.dayofweek
    
    # Document status features (encode as binary)
    for doc_type in ['drivers_license', 'vehicle_registration', 'insurance', 'background_check']:
        status_col = f'{doc_type}_status'
        df_features[f'{doc_type}_is_verified'] = (df_features[status_col] == 'verified').astype(int)
        df_features[f'{doc_type}_is_pending'] = (df_features[status_col] == 'pending').astype(int)
        df_features[f'{doc_type}_is_rejected'] = (df_features[status_col] == 'rejected').astype(int)
        df_features[f'{doc_type}_is_missing'] = (df_features[status_col] == 'missing').astype(int)
    
    # Select features for model
    feature_columns = [
        'city_encoded',
        'country_encoded',
        'submission_hour',
        'submission_month',
        'submission_day',
        'submission_dayofweek',
        'is_peak_hour',
        'resubmission_count',
        'missing_doc_count',
        'rejected_doc_count',
        # Document status features
        'drivers_license_is_verified', 'drivers_license_is_pending', 
        'drivers_license_is_rejected', 'drivers_license_is_missing',
        'vehicle_registration_is_verified', 'vehicle_registration_is_pending',
        'vehicle_registration_is_rejected', 'vehicle_registration_is_missing',
        'insurance_is_verified', 'insurance_is_pending',
        'insurance_is_rejected', 'insurance_is_missing',
        'background_check_is_verified', 'background_check_is_pending',
        'background_check_is_rejected', 'background_check_is_missing',
    ]
    
    X = df_features[feature_columns]
    y_classification = df_features['is_delayed']  # Binary: delayed or not
    y_regression = df_features['total_processing_hours']  # Continuous: hours
    
    # Save encoders for later use
    encoders = {
        'city': le_city,
        'country': le_country,
        'feature_columns': feature_columns
    }
    
    print(f"Created {len(feature_columns)} features")
    
    return X, y_classification, y_regression, encoders, df_features

def train_classification_model(X, y):
    """Train binary classification model (delayed vs not delayed)"""
    
    print("\n" + "="*60)
    print("TRAINING CLASSIFICATION MODEL (Delay Prediction)")
    print("="*60)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    print(f"Delayed applications in training: {y_train.sum()} ({y_train.sum()/len(y_train)*100:.1f}%)")
    
    # Train Random Forest Classifier
    print("\nTraining Random Forest Classifier...")
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    
    clf.fit(X_train, y_train)
    
    # Evaluate
    train_score = clf.score(X_train, y_train)
    test_score = clf.score(X_test, y_test)
    
    print(f"\n✅ Model trained successfully!")
    print(f"Training Accuracy: {train_score:.3f}")
    print(f"Test Accuracy: {test_score:.3f}")
    
    # Predictions
    y_pred = clf.predict(X_test)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Not Delayed', 'Delayed']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"True Negatives: {cm[0,0]}, False Positives: {cm[0,1]}")
    print(f"False Negatives: {cm[1,0]}, True Positives: {cm[1,1]}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': clf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return clf, feature_importance

def train_regression_model(X, y):
    """Train regression model (predict actual processing hours)"""
    
    print("\n" + "="*60)
    print("TRAINING REGRESSION MODEL (Processing Time Prediction)")
    print("="*60)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    print(f"Average processing time in training: {y_train.mean():.2f} hours")
    
    # Train Random Forest Regressor
    print("\nTraining Random Forest Regressor...")
    reg = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    
    reg.fit(X_train, y_train)
    
    # Evaluate
    train_score = reg.score(X_train, y_train)
    test_score = reg.score(X_test, y_test)
    
    print(f"\n✅ Model trained successfully!")
    print(f"Training R² Score: {train_score:.3f}")
    print(f"Test R² Score: {test_score:.3f}")
    
    # Predictions
    y_pred = reg.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    print(f"\nMean Absolute Error: {mae:.2f} hours ({mae/24:.2f} days)")
    
    # Show some example predictions
    print("\nSample Predictions (first 5):")
    comparison = pd.DataFrame({
        'Actual (hours)': y_test.iloc[:5].values,
        'Predicted (hours)': y_pred[:5],
        'Error (hours)': y_test.iloc[:5].values - y_pred[:5]
    })
    print(comparison.to_string(index=False))
    
    return reg

def save_models(clf, reg, encoders, feature_importance):
    """Save trained models and artifacts"""
    
    print("\n" + "="*60)
    print("SAVING MODELS")
    print("="*60)
    
    # Save models
    joblib.dump(clf, 'delay_classifier.pkl')
    print("✅ Saved delay_classifier.pkl")
    
    joblib.dump(reg, 'time_regressor.pkl')
    print("✅ Saved time_regressor.pkl")
    
    joblib.dump(encoders, 'encoders.pkl')
    print("✅ Saved encoders.pkl")
    
    # Save feature importance
    feature_importance.to_csv('feature_importance.csv', index=False)
    print("✅ Saved feature_importance.csv")
    
    # Save model metadata
    metadata = {
        'model_type': 'Random Forest',
        'classification_model': 'delay_classifier.pkl',
        'regression_model': 'time_regressor.pkl',
        'encoders': 'encoders.pkl',
        'feature_count': len(encoders['feature_columns']),
        'features': encoders['feature_columns']
    }
    
    with open('model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print("✅ Saved model_metadata.json")

def main():
    """Main training pipeline"""
    
    print("="*60)
    print("VENDOR APPROVAL DELAY PREDICTION - MODEL TRAINING")
    print("="*60)
    
    # Load data
    df = load_and_prepare_data()
    
    # Engineer features
    X, y_classification, y_regression, encoders, df_features = engineer_features(df)
    
    # Train classification model (delayed vs not delayed)
    clf, feature_importance = train_classification_model(X, y_classification)
    
    # Train regression model (predict processing hours)
    reg = train_regression_model(X, y_regression)
    
    # Save models
    save_models(clf, reg, encoders, feature_importance)
    
    print("\n" + "="*60)
    print("✅ MODEL TRAINING COMPLETE!")
    print("="*60)
    print("\nModels are ready to use for predictions in the dashboard.")

if __name__ == "__main__":
    main()
