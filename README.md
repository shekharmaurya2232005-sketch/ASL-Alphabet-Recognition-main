# ASL-Alphabet-Recognition-main

Real-time American Sign Language alphabet recognition using MediaPipe hand landmarks and Machine Learning.

## Features

- Real-time webcam hand gesture recognition
- A-Z alphabet prediction
- Space and delete gesture support
- Sentence formation

## Technologies Used

- Python
- OpenCV
- MediaPipe
- Scikit-learn
- XGBoost
- TensorFlow

## Pipeline

Camera
-->
MediaPipe Hand Landmarks
-->
Feature Extraction
-->
StandardScaler
-->
ML Model
-->
Alphabet Prediction

## Models Used

- XGBoost Classifier
- TensorFlow MLP Neural Network

## Dataset

ASL Alphabet Dataset from Kaggle.

(Dataset is not included due to size.)

## Installation

```bash
pip install -r requirements.txt
