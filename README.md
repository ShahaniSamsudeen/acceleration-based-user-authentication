# Acceleration-Based Continuous User Authentication

A machine learning based continuous authentication system that identifies users using smartphone accelerometer and gyroscope motion data. The project applies signal preprocessing, feature engineering, neural networks, and behavioral biometric analysis to recognize user-specific walking patterns. 

## Overview

This system uses motion sensor data collected from 10 users during walking sessions to perform continuous authentication. The project investigates how behavioral biometrics can improve mobile security beyond traditional passwords and PINs. 

The authentication pipeline includes:

* Signal preprocessing
* FFT-based filtering
* Segmentation
* Feature extraction
* Feature selection
* Neural network training
* Random Forest classification
* Cross-day authentication evaluation

---

# Dataset

* 10 users
* Accelerometer + gyroscope data
* 6-axis motion signals:

  * AX, AY, AZ
  * GX, GY, GZ
* Two separate walking sessions (Day1 & Day2)
* ~30–32Hz sampling rate 

---

# Preprocessing

The raw motion signals were cleaned and processed before training.

Implemented preprocessing steps:

* Missing value removal
* Outlier removal
* FFT-based 5Hz low-pass filtering
* Signal segmentation
* Z-score normalization

Segmentation settings:

* Window size: 120
* 50% overlap 

---

# Feature Engineering

A total of **206 features** were extracted from accelerometer and gyroscope signals. 

### Time-Domain Features

* Mean
* Standard deviation
* Variance
* RMS
* Energy
* IQR
* Skewness
* Kurtosis
* MAV
* SMA
* Crest Factor
* Zero Crossing Rate
* Mean Crossing Rate
* Magnitude
* Orientation

### Frequency-Domain Features

* Dominant Frequency
* Spectral Energy
* Spectral Entropy
* Spectral Centroid
* Spectral Spread
* Spectral Kurtosis
* Spectral Flatness
* PAPR
* Spectral Energy Ratio

### Correlation Features

* Corr(XY, YZ, XZ)
* Cov(XY, YZ, XZ) 

---

# Models Used

## Feedforward Neural Network (FNN)

* 2 hidden layers
* ReLU activation
* Softmax output layer
* Scaled Conjugate Gradient (SCG) training

## Random Forest (RF)

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* FAR
* FRR
* EER 

---

# Results

## Optimized FNN Performance

| Dataset  | Accuracy | EER   |
| -------- | -------- | ----- |
| Day1     | 99.21%   | 0.41% |
| Day2     | 90.31%   | 2.02% |
| CrossDay | 73.38%   | 7.93% |
| Combined | 98.96%   | 0.14% |

## Random Forest Performance

| Dataset  | Accuracy | EER   |   |
| -------- | -------- | ----- | - |
| Day1     | 99.45%   | 0.08% |   |
| Day2     | 99.82%   | 0.00% |   |
| CrossDay | 89.38%   | 0.93% |   |
| Combined | 99.17%   | 0.12% |   |

---

# Key Findings

* Hyperparameter optimization significantly improved FNN performance
* RF achieved near-perfect single-session authentication accuracy
* Cross-day evaluation revealed behavioral drift challenges
* Feature engineering and preprocessing strongly impacted model performance
* Continuous authentication using motion biometrics is highly effective for mobile security 

---

# Project Structure

```text id="9d3g0q"
├── script1.m
├── script2.m
├── script3.m
├── datasets/
└── README.md
```

### Scripts

* `script1.m` → preprocessing, segmentation, feature extraction
* `script2.m` → model training and evaluation
* `script3.m` → optimization and hyperparameter tuning

---

# Technologies Used

* MATLAB
* Machine Learning
* Neural Networks
* Random Forest
* Signal Processing
* FFT Filtering
* Feature Engineering
* Behavioral Biometrics
* Continuous Authentication
