from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle

app = Flask(__name__)
CORS(app)

# Load models
crop_model = pickle.load(open("crop_model.pkl", "rb"))
fert_model = pickle.load(open("fert_model.pkl", "rb"))
le_soil = pickle.load(open("le_soil.pkl", "rb"))
le_crop = pickle.load(open("le_crop.pkl", "rb"))
le_fert = pickle.load(open("le_fertilizer.pkl", "rb"))

@app.route('/')
def serve_home():
    return send_from_directory('templates', 'home.html')

@app.route('/aboutus.html')
def serve_aboutus():
    return send_from_directory('templates', 'aboutus.html')

@app.route('/contactus.html')
def serve_contactus():
    return send_from_directory('templates', 'contactus.html')

@app.route('/feedback.html')
def serve_feedback():
    return send_from_directory('templates', 'feedback.html')



@app.route('/index.html')
def serve_index():
    return send_from_directory('templates', 'index.html')

@app.route('/result.html')
def serve_result():
    return send_from_directory('templates', 'result.html')

# Remove this route if you put style.css in /static
# @app.route('/style.css')
# def serve_css():
#     return send_from_directory('templates', 'style.css')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    soil_encoded = le_soil.transform([data['Soil_color']])[0]
    features = [[
        soil_encoded,
        data['Nitrogen'],
        data['Phosphorus'],
        data['Potassium'],
        data['pH'],
        data['Rainfall'],
        data['Temperature']
    ]]

    crop_code = crop_model.predict(features)[0]
    crop_name = le_crop.inverse_transform([crop_code])[0]

    fert_code = fert_model.predict(features)[0]
    fert_name = le_fert.inverse_transform([fert_code])[0]

    link = f"https://www.google.com/search?q={crop_name}+cultivation+guide"

    return jsonify({
        'crop': crop_name,
        'fertilizer': fert_name,
        'link': link
    })

if __name__ == '__main__':
    app.run(debug=True)
