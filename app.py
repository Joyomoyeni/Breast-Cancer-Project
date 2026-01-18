"""
Breast Cancer Prediction Flask Application
Web interface for predicting breast cancer diagnosis (benign/malignant)
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load model and preprocessing artifacts
MODEL_PATH = 'model/breast_cancer_model.pkl'
SCALER_PATH = 'model/breast_cancer_scaler.pkl'
FEATURES_PATH = 'model/breast_cancer_features.pkl'
STATS_PATH = 'model/breast_cancer_feature_stats.pkl'

# Global variables for model artifacts
model = None
scaler = None
feature_cols = None
feature_stats = None

def load_model_artifacts():
    """Load all model artifacts"""
    global model, scaler, feature_cols, feature_stats
    
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        feature_cols = joblib.load(FEATURES_PATH)
        feature_stats = joblib.load(STATS_PATH)
        print("Model artifacts loaded successfully!")
        return True
    else:
        print("Model not found. Please run model_training.py first.")
        return False

@app.route('/')
def home():
    """Render the home page"""
    # Pass feature statistics to the template for default values
    stats = {}
    if feature_stats:
        for feature in feature_cols:
            stats[feature] = {
                'mean': round(feature_stats[feature]['mean'], 2),
                'min': round(feature_stats[feature]['min'], 2),
                'max': round(feature_stats[feature]['max'], 2)
            }
    return render_template('index.html', feature_stats=stats)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Get form data
        data = request.form
        
        # Extract features in the correct order
        features = []
        for feature in feature_cols:
            value = float(data.get(feature, 0))
            features.append(value)
        
        features = np.array([features])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        # Determine diagnosis
        # 0 = Malignant, 1 = Benign
        is_benign = bool(prediction)
        benign_prob = probability[1]
        malignant_prob = probability[0]
        
        if is_benign:
            diagnosis = "Benign"
            confidence = benign_prob
            risk_level = "Low Risk"
            recommendation = "The tumor characteristics suggest a benign (non-cancerous) growth. However, please follow up with your healthcare provider for confirmation."
        else:
            diagnosis = "Malignant"
            confidence = malignant_prob
            risk_level = "High Risk"
            recommendation = "The tumor characteristics suggest potential malignancy. Please consult with an oncologist immediately for further diagnostic tests and evaluation."
        
        # Determine confidence level description
        if confidence > 0.9:
            confidence_desc = "Very High"
        elif confidence > 0.75:
            confidence_desc = "High"
        elif confidence > 0.6:
            confidence_desc = "Moderate"
        else:
            confidence_desc = "Low"
        
        return jsonify({
            'success': True,
            'diagnosis': diagnosis,
            'is_benign': is_benign,
            'confidence': float(confidence),
            'confidence_desc': confidence_desc,
            'benign_probability': float(benign_prob),
            'malignant_probability': float(malignant_prob),
            'risk_level': risk_level,
            'recommendation': recommendation
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.json
        
        features = []
        for feature in feature_cols:
            value = float(data.get(feature, 0))
            features.append(value)
        
        features = np.array([features])
        features_scaled = scaler.transform(features)
        
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        return jsonify({
            'success': True,
            'prediction': 'Benign' if prediction == 1 else 'Malignant',
            'benign_probability': float(probability[1]),
            'malignant_probability': float(probability[0])
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    if load_model_artifacts():
        app.run(debug=True, host='0.0.0.0', port=5002)
    else:
        print("Please train the model first by running: python model_training.py")
