# ============================================================
# Brain Tumor Classification - Flask Web App
# ============================================================
# A simple web app that takes an MRI brain image as input
# and predicts the tumor class using a trained CNN model.
# Classes: glioma, meningioma, notumor, pituitary
# ============================================================

import os
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# ------------------------------------------------------------
# App Configuration
# ------------------------------------------------------------
app = Flask(__name__)

# Folder where uploaded images will be saved
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Only allow image files
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# ------------------------------------------------------------
# Load the trained model (loaded once when the server starts)
# ------------------------------------------------------------
MODEL_PATH = 'brain_tumor_model.h5'
model = load_model(MODEL_PATH)
print("[OK] Model loaded successfully!")

# Class labels (must match the order used during training)
CLASS_LABELS = ['glioma', 'meningioma', 'notumor', 'pituitary']


# ------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------
def allowed_file(filename):
    """Check if the uploaded file has an allowed image extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_tumor(img_path):
    """
    Load an image, preprocess it, and return the predicted class + confidence.

    Steps:
    1. Load image and resize to 224x224 (model's expected input size)
    2. Convert to numpy array
    3. Normalize pixel values to [0, 1]
    4. Add batch dimension (model expects shape: (1, 224, 224, 3))
    5. Run prediction
    6. Return class name and confidence percentage
    """
    # Load and resize image
    img = image.load_img(img_path, target_size=(224, 224))

    # Convert image to numpy array (shape: 224, 224, 3)
    img_array = image.img_to_array(img)

    # Normalize pixel values from [0, 255] to [0, 1]
    img_array = img_array / 255.0

    # Add batch dimension (shape becomes: 1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)

    # Get prediction probabilities for each class
    predictions = model.predict(img_array)

    # Get the index of the highest probability
    predicted_index = np.argmax(predictions[0])

    # Get the class name and confidence
    predicted_class = CLASS_LABELS[predicted_index]
    confidence = round(float(predictions[0][predicted_index]) * 100, 2)

    return predicted_class, confidence


# ------------------------------------------------------------
# Routes
# ------------------------------------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    """Main page - handles both displaying the form and processing uploads."""

    # Default values (nothing to show yet)
    prediction = None
    confidence = None
    img_path = None

    if request.method == 'POST':
        # Check if a file was uploaded
        if 'file' not in request.files:
            return redirect(request.url)

        file = request.files['file']

        # Check if user actually selected a file
        if file.filename == '':
            return redirect(request.url)

        # Validate and save the file
        if file and allowed_file(file.filename):
            filename = file.filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Run prediction
            prediction, confidence = predict_tumor(filepath)

            # Path for displaying the image in HTML
            img_path = url_for('static', filename=f'uploads/{filename}')

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        img_path=img_path
    )


# ------------------------------------------------------------
# Run the App
# ------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)
