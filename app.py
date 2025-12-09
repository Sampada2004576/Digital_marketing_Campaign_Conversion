from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

model_path = 'model_xgb.pkl'
loaded_model = pickle.load(open(model_path, 'rb'))
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract data from form
    int_features = [int(x) for x in request.form.values()]
    final_features = [np.array(int_features)]


    prediction = loaded_model.predict(final_features)
    output = 'Placed' if prediction[0] == 1 else 'Not Placed'

    return render_template('index.html', prediction_text='Prediction: {}'.format(output))

if __name__ == "__main__":
    print("Flask server started...")
    app.run(debug=True)