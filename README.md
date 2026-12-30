# ❤️ ECG Heartbeat Classification & Airline Delay DNN

[![Open In Colab (ECG)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NadaHaimn/ecg-heartbeat-classification/blob/main/ECG_Heartbeat_MITBIH_Classification_v2.ipynb)
[![Open In Colab (Airline DNN)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NadaHaimn/ecg-heartbeat-classification/blob/main/Airline_Delay_DNN.ipynb)

Applied healthcare machine learning and deep learning notebooks paired with an interactive **Streamlit** MIT-BIH ECG waveform explorer and arrhythmia classifier.

## Repository Contents

| File | Description |
| --- | --- |
| [`ecg_app.py`](ecg_app.py) | Streamlit web app for inspecting MIT-BIH ECG heartbeat waveforms (5 arrhythmia classes) and training/evaluating a Random Forest classifier |
| [`ECG_Heartbeat_MITBIH_Classification_v2.ipynb`](ECG_Heartbeat_MITBIH_Classification_v2.ipynb) | MIT-BIH heartbeat classification notebook (SMOTE, `StandardScaler`, Logistic Regression, `LinearSVC`, Decision Tree, Random Forest) |
| [`Airline_Delay_DNN.ipynb`](Airline_Delay_DNN.ipynb) | Multi-class `TensorFlow/Keras` Deep Neural Network for airline delay causes (`sparse_categorical_crossentropy`, EarlyStopping) |
| [`requirements.txt`](requirements.txt) | Validated Python dependencies (`streamlit`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`) |

## Quick Start

```bash
pip install -r requirements.txt
streamlit run ecg_app.py
```
