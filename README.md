# ML-Driver-Monitor
### Machine Learning-Based Driver Behavior Analysis and Safety Monitoring System

An AI-powered driver safety monitoring system that combines Computer Vision, Deep Learning, Feature Engineering, and Machine Learning to analyze driver behavior in real time.

The system extracts meaningful driver-related features from camera input and uses supervised machine learning models to classify driver behavior into four categories:

- Alert
- Drowsy
- Distracted
- Phone Usage

---

## Project Overview

Driver drowsiness, distraction, and mobile phone usage are major safety concerns while driving.

ML-Driver-Monitor aims to develop an intelligent monitoring system that:

- Monitors driver behavior through a camera.
- Extracts facial landmarks and head-pose features.
- Detects mobile phone usage using YOLOv8.
- Performs data preprocessing and feature engineering.
- Trains and evaluates supervised machine learning models.
- Selects the best-performing classification model.
- Performs real-time driver behavior prediction.

## System Architecture

```text
             CAMERA INPUT
                  |
                  v
           OpenCV Processing
                  |
                  v
          MediaPipe + YOLOv8
                  |
                  v
           FEATURE EXTRACTION
                  |
                  v
             10 FEATURES
                  |
                  v
          DATA PREPROCESSING
                  |
                  v
          FEATURE ENGINEERING
                  |
                  v
       MACHINE LEARNING MODELS
                  |
        +---------+---------+
        |         |         |
        v         v         v
       LR         RF        SVM
        |         |         |
        +---------+---------+
                  |
                  v
           MODEL EVALUATION
                  |
                  v
          RANDOM FOREST MODEL
                  |
                  v
          REAL-TIME PREDICTION
                  |
        +---------+---------+
        |         |         |
        v         v         v
      Alert    Drowsy   Distracted
                  |
                  v
             Phone Usage
```

## Key Features

### 1. Drowsiness Detection

Uses MediaPipe facial landmarks to calculate the Eye Aspect Ratio (EAR).

Features:
- Eye Aspect Ratio (EAR)
- Eye closure duration

### 2. Driver Distraction Detection

Uses facial transformation data to estimate head orientation.

Extracted features:
- Yaw
- Pitch
- Roll
- Absolute Yaw
- Absolute Pitch
- Head Movement

### 3. Phone Usage Detection

Uses YOLOv8 for mobile phone detection.

Extracted features:
- Phone Detection
- Phone Confidence

### 4. Machine Learning-Based Classification

Uses extracted features to classify driver behavior into:

- Alert
- Drowsy
- Distracted
- Phone_Usage

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV, MediaPipe |
| Deep Learning | YOLOv8 |
| Machine Learning | Scikit-learn |
| ML Algorithms | Logistic Regression, Random Forest, SVM |
| Data Science | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Model Management | Joblib |
| Communication | Telegram Bot API |
| Version Control | Git, GitHub |

## Dataset

A custom driver behavior dataset was created using real-time camera-based feature extraction.

**Dataset Information**

| Attribute | Value |
|---|---:|
| Total Observations | 303 |
| Input Features | 10 |
| Behavior Classes | 4 |

### Class Distribution

| Driver State | Samples |
|---|---:|
| Phone Usage | 104 |
| Alert | 74 |
| Drowsy | 74 |
| Distracted | 51 |
| **Total** | **303** |

### Input Features

The machine learning model uses the following 10 features:

| Feature | Description |
|---|---|
| EAR | Eye Aspect Ratio |
| Eye Closure Duration | Duration of detected eye closure |
| Yaw | Horizontal head rotation |
| Pitch | Vertical head rotation |
| Roll | Head tilt rotation |
| Absolute Yaw | Absolute value of yaw |
| Absolute Pitch | Absolute value of pitch |
| Head Movement | Change in head orientation |
| Phone Detection | Whether a phone is detected |
| Phone Confidence | YOLO detection confidence |

## Machine Learning Workflow

The project follows a complete machine learning pipeline:

1. Data Collection
2. Data Cleaning
3. Feature Extraction
4. Feature Engineering
5. Exploratory Data Analysis
6. Train-Test Split
7. Model Training
8. Model Evaluation
9. Hyperparameter Tuning
10. Best Model Selection
11. Real-Time Prediction

## Machine Learning Models

Four model configurations were evaluated:

**1. Logistic Regression**

Used as a baseline classification model.

**2. Random Forest**

An ensemble learning algorithm that combines multiple decision trees to improve classification performance.

**3. Support Vector Machine (SVM)**

Used to identify decision boundaries between different driver behavior classes.

**4. Tuned SVM**

GridSearchCV was used for hyperparameter tuning.

Best parameters:

```python
C = 10
gamma = 'scale'
kernel = 'rbf'
```

## Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 88.52% | 90.57% | 88.52% | 88.81% |
| Random Forest | 90.16% | 91.05% | 90.16% | 90.31% |
| SVM | 88.52% | 92.18% | 88.52% | 88.92% |
| Tuned SVM | 86.89% | 89.75% | 86.89% | 87.33% |

### Best Performing Model: Random Forest

Random Forest achieved the highest F1-score among the evaluated models.

| Metric | Performance |
|---|---:|
| Accuracy | 90.16% |
| Precision | 91.05% |
| Recall | 90.16% |
| F1-Score | 90.31% |

The trained model is saved as:

```text
models/driver_behavior_model.pkl
```

## Exploratory Data Analysis

EDA was performed using Pandas, NumPy, Matplotlib, and Seaborn.

Analysis includes:

- Driver behavior class distribution
- Eye Aspect Ratio analysis
- Yaw and Pitch analysis
- Feature correlation analysis
- Model performance comparison
- Confusion matrix visualization

Generated files are available in:

```text
analysis/
analysis/plots/
```

## Real-Time ML Prediction

The trained Random Forest model is integrated into the real-time monitoring system.

```text
Camera Input
     |
     v
MediaPipe + YOLOv8
     |
     v
Feature Extraction
     |
     v
10 Input Features
     |
     v
Random Forest Model
     |
     v
Driver Behavior Prediction
```

Predicted driver states:

- Alert
- Drowsy
- Distracted
- Phone_Usage

## Project Structure

```text
ML-Driver-Monitor/
│
├── analysis/
│   ├── eda.py
│   ├── create_dashboard_data.py
│   ├── model_comparison.csv
│   ├── tuned_svm_metrics.csv
│   ├── driver_safety_dashboard.csv
│   └── plots/
│       ├── class_distribution.png
│       ├── confusion_matrix.png
│       ├── correlation_heatmap.png
│       ├── ear_by_state.png
│       ├── pitch_by_state.png
│       └── yaw_by_state.png
│
├── data/
│   └── driver_behavior.csv
│
├── models/
│   └── driver_behavior_model.pkl
│
├── collect_data.py
├── train_model.py
├── ml_monitor.py
├── main.py
├── drowsiness.py
├── head_pose.py
├── object_detect.py
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/dharmatejachari/ML-Driver-Safety-Monitor.git
```

```bash
cd ML-Driver-Safety-Monitor
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Collect Training Data

```bash
python collect_data.py
```

During data collection:

| Key | Driver State |
|---|---|
| 1 | ALERT |
| 2 | DROWSY |
| 3 | DISTRACTED |
| 4 | PHONE USAGE |
| Q | QUIT |

Collected data is stored in:

```text
data/driver_behavior.csv
```

### 4. Train Machine Learning Models

```bash
python train_model.py
```

This script performs:

- Dataset loading and preprocessing
- Train-test splitting
- Model training
- Model evaluation
- SVM hyperparameter tuning
- Best model selection
- Model saving

### 5. Run Real-Time ML Monitoring

```bash
python ml_monitor.py
```

The system accesses the camera and performs real-time driver behavior prediction using the trained model.

Press `Q` to stop monitoring.

## Original Safety Monitoring System

The project also includes the original rule-based safety monitoring implementation.

Run:

```bash
python main.py
```

It combines:

- OpenCV
- MediaPipe
- YOLOv8
- Drowsiness Detection
- Head-Pose Analysis
- Phone Detection
- Telegram Alerts

The machine-learning-based implementation is available through:

```bash
python ml_monitor.py
```

## Key Results

| Parameter | Result |
|---|---|
| Dataset Size | 303 Samples |
| Input Features | 10 |
| Behavior Classes | 4 |
| Best Model | Random Forest |
| Accuracy | 90.16% |
| Precision | 91.05% |
| Recall | 90.16% |
| F1-Score | 90.31% |

## Internship Relevance

This project demonstrates practical implementation of:

- Python Programming
- NumPy and Pandas
- Data Preprocessing
- Feature Engineering
- Exploratory Data Analysis
- Supervised Machine Learning
- Scikit-learn
- Model Evaluation and Comparison
- Ensemble Learning
- Hyperparameter Tuning
- Data Visualization

Computer vision and deep learning techniques are used to extract meaningful features from video data, while supervised machine learning is used for driver behavior classification.

## Future Scope

- Increasing dataset size and diversity
- Collecting data from multiple drivers
- Improving real-time prediction stability
- Adding additional driver behavior classes
- Advanced feature engineering
- Deep learning-based behavior classification
- Cloud-based driver safety monitoring
- Mobile application integration
- Advanced analytics dashboards
- Web-based deployment using Flask
- Integration with vehicle safety systems

## Disclaimer

This project is an educational prototype developed for learning and demonstration purposes.

It is not a certified automotive safety system and should not be relied upon as the sole safety mechanism in a vehicle.

---

**Developed as a Machine Learning and Computer Vision project.**