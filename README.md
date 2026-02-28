🌿 Plant Disease Detection and Advisory System
📌 Project Overview

This project is a deep learning based web application that detects plant diseases from leaf images.
It uses a trained MobileNetV2 model (Transfer Learning) to classify plant leaves into different disease categories.

After detecting the disease, the system also shows:

   - Confidence score

   - Top 3 predictions

   - Cause of the disease

   - Suggested treatment

The goal of this project is to create a simple AI-based decision support system for plant disease identification.

🎯 Objectives

- Detect plant diseases using image classification

- Achieve high validation accuracy

- Deploy the trained model using Streamlit

- Provide basic advisory (cause and treatment)

- Build a clean and user-friendly interface

🧠 Model Details

Model Used: MobileNetV2 (Transfer Learning)

Dataset: PlantVillage Dataset

Total Classes: 38

Validation Accuracy: ~95%

Image Size: 224 × 224

Loss Function: Sparse Categorical Crossentropy

Optimizer: Adam

Transfer learning was used to improve accuracy and reduce training time.

⚙️ Technologies Used

- Python

- TensorFlow / Keras

- NumPy

- Streamlit

- Pillow

🗂️ Project Structure
app.py
plant_model.h5
class_names.json
requirements.txt
README.md

app.py → Main Streamlit application

plant_model.h5 → Trained deep learning model

class_names.json → List of disease categories

requirements.txt → Required Python libraries

🚀 How to Run Locally

Install dependencies: pip install -r requirements.txt

Run the application: streamlit run app.py

Open the browser and upload a leaf image.

🌍 Deployment

The application is deployed using Streamlit Community Cloud.

It runs online and can be accessed through a public link.

📊 Features

- Upload leaf image

- Real-time disease prediction

- Confidence bar visualization

- Top 3 predicted classes

- Cause and treatment suggestions

- Clean and responsive UI

🔮 Future Improvements

- Add real-time camera detection

- Improve advisory section with more detailed agricultural guidance

- Add multilingual support

- Improve dataset with real-field images

👨‍🎓 Academic Information

This project was developed as part of the MCA Final Semester Major Project.