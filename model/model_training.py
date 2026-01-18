"""
Breast Cancer Prediction Model Training
Uses the Wisconsin Breast Cancer Dataset to predict malignant vs benign tumors
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load the breast cancer dataset"""
    data = load_breast_cancer()
    
    # Create DataFrame
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target  # 0 = malignant, 1 = benign
    
    # Create more readable feature names
    feature_mapping = {
        'mean radius': 'radius_mean',
        'mean texture': 'texture_mean',
        'mean perimeter': 'perimeter_mean',
        'mean area': 'area_mean',
        'mean smoothness': 'smoothness_mean',
        'mean compactness': 'compactness_mean',
        'mean concavity': 'concavity_mean',
        'mean concave points': 'concave_points_mean',
        'mean symmetry': 'symmetry_mean',
        'mean fractal dimension': 'fractal_dimension_mean',
        'radius error': 'radius_se',
        'texture error': 'texture_se',
        'perimeter error': 'perimeter_se',
        'area error': 'area_se',
        'smoothness error': 'smoothness_se',
        'compactness error': 'compactness_se',
        'concavity error': 'concavity_se',
        'concave points error': 'concave_points_se',
        'symmetry error': 'symmetry_se',
        'fractal dimension error': 'fractal_dimension_se',
        'worst radius': 'radius_worst',
        'worst texture': 'texture_worst',
        'worst perimeter': 'perimeter_worst',
        'worst area': 'area_worst',
        'worst smoothness': 'smoothness_worst',
        'worst compactness': 'compactness_worst',
        'worst concavity': 'concavity_worst',
        'worst concave points': 'concave_points_worst',
        'worst symmetry': 'symmetry_worst',
        'worst fractal dimension': 'fractal_dimension_worst'
    }
    
    df.columns = [feature_mapping.get(col, col) for col in df.columns]
    
    return df, data.feature_names, data.target_names

def select_important_features():
    """Select the most important features for prediction"""
    # These are the most predictive features based on domain knowledge and feature importance
    selected_features = [
        'radius_mean',
        'texture_mean',
        'perimeter_mean',
        'area_mean',
        'smoothness_mean',
        'compactness_mean',
        'concavity_mean',
        'concave_points_mean',
        'symmetry_mean',
        'radius_worst',
        'texture_worst',
        'perimeter_worst',
        'area_worst',
        'concavity_worst',
        'concave_points_worst'
    ]
    return selected_features

def train_model():
    """Train the breast cancer prediction model"""
    print("=" * 60)
    print("BREAST CANCER PREDICTION MODEL TRAINING")
    print("=" * 60)
    
    # Load data
    print("\n[1] Loading Wisconsin Breast Cancer Dataset...")
    df, original_features, target_names = load_and_prepare_data()
    print(f"    Loaded {len(df)} samples")
    print(f"    Benign: {sum(df['target'] == 1)} | Malignant: {sum(df['target'] == 0)}")
    
    # Select features
    print("\n[2] Selecting important features...")
    feature_cols = select_important_features()
    print(f"    Selected {len(feature_cols)} features")
    
    X = df[feature_cols].values
    y = df['target'].values
    
    # Split data
    print("\n[3] Splitting data into train/validation sets...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Training samples: {len(X_train)}")
    print(f"    Validation samples: {len(X_val)}")
    
    # Scale features
    print("\n[4] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train model
    print("\n[5] Training Gradient Boosting Classifier...")
    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=4,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    print("\n[6] Evaluating model performance...")
    y_train_pred = model.predict(X_train_scaled)
    y_val_pred = model.predict(X_val_scaled)
    y_val_proba = model.predict_proba(X_val_scaled)[:, 1]
    
    train_accuracy = accuracy_score(y_train, y_train_pred)
    val_accuracy = accuracy_score(y_val, y_val_pred)
    val_auc = roc_auc_score(y_val, y_val_proba)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    
    print("\n" + "-" * 40)
    print("MODEL PERFORMANCE METRICS")
    print("-" * 40)
    print(f"Training Accuracy:    {train_accuracy:.4f}")
    print(f"Validation Accuracy:  {val_accuracy:.4f}")
    print(f"Validation AUC-ROC:   {val_auc:.4f}")
    print(f"CV Mean Accuracy:     {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    print("\n" + "-" * 40)
    print("CLASSIFICATION REPORT (Validation)")
    print("-" * 40)
    print(classification_report(y_val, y_val_pred, target_names=['Malignant', 'Benign']))
    
    print("-" * 40)
    print("CONFUSION MATRIX")
    print("-" * 40)
    cm = confusion_matrix(y_val, y_val_pred)
    print(f"True Negatives (Malignant correctly identified):  {cm[0][0]}")
    print(f"False Positives (Malignant classified as Benign): {cm[0][1]}")
    print(f"False Negatives (Benign classified as Malignant): {cm[1][0]}")
    print(f"True Positives (Benign correctly identified):     {cm[1][1]}")
    
    # Feature importance
    print("\n" + "-" * 40)
    print("FEATURE IMPORTANCES")
    print("-" * 40)
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for idx, row in feature_importance.iterrows():
        print(f"    {row['feature']:25s}: {row['importance']:.4f}")
    
    # Save model and artifacts
    print("\n[7] Saving model and preprocessing artifacts...")
    joblib.dump(model, 'breast_cancer_model.pkl')
    joblib.dump(scaler, 'breast_cancer_scaler.pkl')
    joblib.dump(feature_cols, 'breast_cancer_features.pkl')
    
    # Save feature statistics for reference
    feature_stats = df[feature_cols].describe().to_dict()
    joblib.dump(feature_stats, 'breast_cancer_feature_stats.pkl')
    
    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETE!")
    print("=" * 60)
    print("\nSaved files:")
    print("    - breast_cancer_model.pkl")
    print("    - breast_cancer_scaler.pkl")
    print("    - breast_cancer_features.pkl")
    print("    - breast_cancer_feature_stats.pkl")
    
    print("\n" + "-" * 40)
    print("IMPORTANT MEDICAL DISCLAIMER")
    print("-" * 40)
    print("This model is for educational purposes only.")
    print("It should NOT be used for actual medical diagnosis.")
    print("Always consult a qualified healthcare professional.")
    
    return model, scaler, feature_cols

if __name__ == "__main__":
    train_model()
