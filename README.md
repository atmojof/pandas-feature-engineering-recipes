# 🐼 Pandas Feature Engineering Recipes

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Pandas Core](https://img.shields.io/badge/Library-Pandas-orange.svg)](https://pandas.pydata.org/)
[![NumPy Core](https://img.shields.io/badge/Library-NumPy-green.svg)](https://numpy.org/)
[![Portfolio Quality](https://img.shields.io/badge/Portfolio-Recruiter%20Ready-success.svg)]()
[![Code License](https://img.shields.io/badge/License-MIT-success.svg)](LICENSE)

A modular Python repository demonstrating production-ready feature engineering techniques using **Pandas** and **NumPy**. This project simulates a raw data pipeline that takes noisy, skewed customer log data and transforms it into model-ready numerical matrices. 

---

## 🗺️ Repository Map

```
pandas-feature-engineering-recipes/
├── datasets/
│   ├── raw_customer_activity.csv     # Dynamically generated raw test data
│   └── model_ready_features.csv      # Clean feature-engineered output dataset
├── recipes/
│   ├── missing_values/
│   │   └── imputers.py               # Imputation (Median, mode, conditional group aggregates)
│   ├── categorical_encoding/
│   │   └── encoders.py               # One-hot, frequency, and smoothed target encoding
│   ├── numerical_scaling/
│   │   └── scalers.py                # Z-score, MinMax, log transforms, and IQR outlier clipping
│   ├── datetime_features/
│   │   └── time_extractor.py         # Time extraction and cyclical sine/cosine encoding
│   └── aggregations/
│       └── group_aggregates.py       # Group aggregates, shift lags, and running cumulative sums
├── scripts/
│   └── build_features_pipeline.py    # Main script executing the end-to-end pipeline
├── LICENSE                           # Open-source license
└── README.md                         # Main project documentation
```

---

## ⚡ Quickstart: Running the Pipeline

This project includes a pipeline orchestration script that generates mock customer records, runs them through the entire processing sequence, and exports the final feature set.

### 1. Prerequisites
Ensure you have `pandas` and `numpy` installed:
```bash
pip install pandas numpy
```

### 2. Execution
Run the end-to-end pipeline:
```bash
python scripts/build_features_pipeline.py
```

This will output diagnostic logs detailing each transformation stage and save the outputs to the `datasets/` directory.

---

## 💡 Highlighted Advanced Techniques

### 1. Smoothed Target Encoding
Target encoding converts category strings to numerical rates based on the target variable. However, small categories are highly prone to overfitting. We implement **m-estimate smoothing** to address this:
$$\text{Encoded} = \frac{n \times \mu_{\text{category}} + m \times \mu_{\text{global}}}{n + m}$$
This pulls low-frequency category counts closer to the global mean, preventing overfitting.

*Implementation can be viewed in [recipes/categorical_encoding/encoders.py](recipes/categorical_encoding/encoders.py).*

### 2. Cyclical Time Feature Encoding
Standard datetime parts (like hour `0` and hour `23`) represent close points in time but are numerically far apart. We transform them using Sine and Cosine waves to preserve their cyclical relationship:
$$\text{Hour}_{\text{sin}} = \sin\left(\frac{2 \pi \times \text{Hour}}{24}\right), \quad \text{Hour}_{\text{cos}} = \cos\left(\frac{2 \pi \times \text{Hour}}{24}\right)$$

*Implementation can be viewed in [recipes/datetime_features/time_extractor.py](recipes/datetime_features/time_extractor.py).*

### 3. Outlier Clipping
Instead of removing records containing outliers (which reduces dataset volume and introduces bias), we cap outliers to the upper/lower fences computed via the **Interquartile Range (IQR)**:
$$\text{Upper Fence} = Q_3 + (1.5 \times \text{IQR})$$
$$\text{Lower Fence} = Q_1 - (1.5 \times \text{IQR})$$

*Implementation can be viewed in [recipes/numerical_scaling/scalers.py](recipes/numerical_scaling/scalers.py).*

---

## 🎓 Skills Demonstrated (For Recruiters)

This repository serves as a portfolio demonstration of several key competencies:
* **Clean Code & Modular Design**: Feature transformations are written as separate, pure functions with strict type hinting, docstrings, and copy-safety (`df.copy()`).
* **Pandas Performance Optimization**: Preference for vectorized operations (e.g., `.transform`, `.map`, `.shift`, `.cumsum`) over manual python loops.
* **Feature Engineering Knowledge**: Practical implementation of mathematical transformations (cyclical waves, log transforms, IQR fencing) required for high-performing machine learning models.

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
