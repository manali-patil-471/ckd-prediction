%%writefile app.py
from flask import Flask, request, render_template
import numpy as np
import joblib
import os

app = Flask(__name__)

PIPELINE_PATH = 'best_model_pipeline.pkl'
FEATURES_PATH = 'feature_names.pkl'

pipeline = joblib.load(PIPELINE_PATH)
feature_names = joblib.load(FEATURES_PATH)

@app.route('/')
def home():
    return render_template('homee.html', features=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        values = []
        for fname in feature_names:
            v = request.form.get(fname)
            if v is None or v == '':
                return render_template('result.html', prediction=f"Missing value for: {fname}")
            values.append(float(v))
        X_input = np.array([values])
        pred = pipeline.predict(X_input)[0]
        prob = None
        if hasattr(pipeline, "predict_proba"):
            prob = pipeline.predict_proba(X_input)[0].max()
        result_text = "🩺 CKD Positive" if int(pred) == 1 else "✅ CKD Negative"
        return render_template('result.html', prediction=result_text, probability=prob)
    except Exception as e:
        return render_template('result.html', prediction=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
