from flask import Flask, render_template, request
from ultralytics import YOLO
import os

app = Flask(__name__)

# ===== PATHS =====
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ===== Load Model =====
model = YOLO("best.pt")  # Make sure best.pt is in same folder


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    if file.filename == '':
        return "No file selected"

    # Save uploaded file
    upload_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(upload_path)

    # Run detection
    results = model(upload_path)

    # Save result output
    result_filename = "pred_" + file.filename
    result_path = os.path.join(RESULT_FOLDER, result_filename)
    results[0].save(filename=result_path)

    return render_template("index.html",
                           uploaded_image=file.filename,
                           result_image=result_filename)


if __name__ == '__main__':
    app.run(debug=True)
