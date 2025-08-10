from flask import Flask, request, render_template
import numpy as np
import joblib

app = Flask(__name__)
model = joblib.load("best_model.pkl")

feature_names = ['age', 'bp', 'sg', 'al', 'su',
                 'bgr', 'bu', 'sc', 'sod', 'pot',
                 'hemo', 'pcv', 'wc', 'rc']

@app.route('/')
def home():
    return render_template('home.html', features=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    features = [float(request.form.get(key)) for key in feature_names]
    input_array = np.array([features])
    prediction = model.predict(input_array)[0]
    result = "🩺 CKD Positive" if prediction == 1 else "✅ CKD Negative"
    return render_template('result.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
