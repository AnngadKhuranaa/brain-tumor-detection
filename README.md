# 🧠 Brain Tumor Detection using MRI & CNN

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-lightgrey.svg)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## 📌 Overview
This project presents an end-to-end Deep Learning solution for classifying brain tumors from MRI scans. Leveraging **Convolutional Neural Networks (CNNs)** and **Transfer Learning**, the model analyzes an uploaded MRI image and categorizes it into one of four distinct classes. To make the model accessible, it is integrated into a clean, modern **Flask web application** that provides real-time predictions with confidence scoring.

## ✨ Features
- **Accurate Image Classification:** Classifies MRI scans into 4 distinct categories.
- **Confidence Scoring:** Outputs the model's confidence percentage alongside the diagnosis.
- **Modern Web Interface:** A premium, intuitive UI with glassmorphism design, image previews, and smooth animations.
- **Modular Pipeline:** Separate notebooks for Exploratory Data Analysis (EDA), model training, and prediction.
- **Beginner-Friendly:** Well-documented code designed for academic submission and easy understanding.

## 🛠️ Tech Stack
- **Deep Learning Framework:** TensorFlow & Keras
- **Web Backend:** Flask (Python)
- **Frontend UI:** HTML5, CSS3, Vanilla JavaScript
- **Data Manipulation & Visualization:** NumPy, Pandas, Matplotlib, Seaborn
- **Development Environment:** Jupyter Notebook

## 📂 Project Structure
```text
MLP/
 ├── archive/                  # MRI image dataset (organized by class)
 ├── static/
 │    └── uploads/             # Temporarily stores images uploaded via the web app
 ├── templates/
 │    └── index.html           # Frontend UI template for the web app
 ├── app.py                    # Flask web application script
 ├── brain_tumor_model.h5      # Trained deep learning model (saved)
 ├── eda.ipynb                 # Exploratory Data Analysis and data visualization
 ├── train.ipynb               # Model architecture definition, training, and evaluation
 ├── predict.ipynb             # Script to run single predictions via notebook
 └── README.md                 # Project documentation (this file)
```

## 📊 Dataset Description
The model is trained on a categorized dataset of MRI brain images containing four classes:
1. **Glioma:** A type of tumor that occurs in the brain and spinal cord.
2. **Meningioma:** A tumor that forms on membranes that cover the brain and spinal cord just inside the skull.
3. **Pituitary Tumor:** Abnormal growths that develop in the pituitary gland.
4. **No Tumor:** Healthy brain scans showing no signs of abnormalities.

## 🧩 Methodology
1. **Data Loading & EDA:** Visualizing class distributions and inspecting image dimensions/pixel intensities to understand the data.
2. **Preprocessing:** Resizing all images to `224x224` pixels, applying pixel normalization (scaling values to `[0, 1]`), and organizing data into training and validation sets.
3. **Model Training:** Utilizing Transfer Learning to extract robust features from the MRI images, followed by dense layers tailored to the 4-class classification problem.
4. **Evaluation:** Analyzing accuracy and loss curves to ensure the model generalizes well without overfitting.
5. **Deployment:** Wrapping the trained model (`.h5` file) in a Flask API to serve predictions through a user-friendly browser interface.

## 🏗️ Model Architecture
The core engine is a Convolutional Neural Network (CNN) enhanced by **Transfer Learning**.
- **Base Model:** A pre-trained architecture (like MobileNetV2 or VGG16) trained on millions of images, utilized here as a powerful feature extractor.
- **Custom Head:** The top layers are replaced with custom Dense (fully connected) layers, ending with a `softmax` activation function to output probability scores for the 4 specific tumor classes.

## ⚙️ How It Works (Input → Output Flow)
1. **Upload:** User uploads an MRI scan (`.jpg` or `.png`) via the web interface.
2. **Preprocess:** The Flask backend resizes the image to `224x224` and normalizes its pixel values.
3. **Inference:** The processed image array is passed into the trained `brain_tumor_model.h5`.
4. **Output:** The model returns a probability array. The app extracts the highest probability, formats it as a percentage, and returns the corresponding Diagnosis and Confidence Score to the user interface.

## 🚀 Installation Steps

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd MLP
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows: venv\Scripts\activate
   # On Mac/Linux: source venv/bin/activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install flask tensorflow numpy matplotlib pandas seaborn
   ```

## 💻 How to Run

### Exploring the Notebooks
To view the analysis and training process, launch Jupyter:
```bash
jupyter notebook
```
- Open `eda.ipynb` to see dataset insights.
- Open `train.ipynb` to see how the model was trained.
- Open `predict.ipynb` for CLI-based testing.

### Running the Web Application
Start the Flask server to interact with the UI:
```bash
python app.py
```
Then, open your web browser and navigate to: **http://127.0.0.1:5000/**

## 📈 Sample Output
When an image is processed, the web app displays:
- **Diagnosis:** e.g., `MENINGIOMA` (Color-coded based on the class)
- **Confidence:** e.g., `98.45%` (Accompanied by a visual progress bar)

## ⚠️ Limitations
- The model's accuracy is constrained by the diversity and size of the training dataset.
- It is designed as an educational tool and **is not intended for clinical or diagnostic use**.
- Performance may vary on MRI scans generated from different scanner types or angles not well-represented in the training data.

## 🔮 Future Improvements
- **Data Augmentation:** Implement advanced augmentation (rotations, zooms) to improve model robustness.
- **Segmentation:** Upgrade from classification to pixel-level segmentation (e.g., using U-Net) to highlight the exact location of the tumor.
- **Explainable AI (XAI):** Integrate Grad-CAM to visualize *where* the model is looking when making a prediction.

## 📸 Screenshots

| Web Interface | Prediction Result |
| :---: | :---: |
| ![Upload UI](https://via.placeholder.com/400x250.png?text=Upload+UI+Screenshot) <br> *Clean, drag-and-drop UI* | ![Result UI](https://via.placeholder.com/400x250.png?text=Prediction+Result+Screenshot) <br> *Instant predictions with confidence scoring* |
> *Note: Replace the placeholder images above with actual screenshots of your running application.*

## 🎓 Conclusion
This project demonstrates the powerful intersection of Deep Learning and Web Development. It serves as a comprehensive portfolio piece showcasing data handling, model training, and end-user application deployment.
