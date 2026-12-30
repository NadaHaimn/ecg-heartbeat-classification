# ❤️ ECG Heartbeat Classification & Airline Delay DNN

Applied machine learning and deep learning notebooks with an interactive **Streamlit** ECG waveform explorer and arrhythmia classifier.

## Contents
- [`ecg_app.py`](ecg_app.py) — Streamlit web app for inspecting MIT-BIH ECG heartbeat waveforms (5 arrhythmia classes) and training/evaluating a Random Forest classifier.
- [`ECG_Heartbeat_MITBIH_Classification_v2.ipynb`](ECG_Heartbeat_MITBIH_Classification_v2.ipynb) — MIT-BIH heartbeat classification notebook with SMOTE balancing, `StandardScaler`, Logistic Regression, `LinearSVC`, Decision Tree, and Random Forest.
- [`Airline_Delay_DNN.ipynb`](Airline_Delay_DNN.ipynb) — Deep Neural Network (`TensorFlow/Keras`) multi-class classifier for airline delay causes with `sparse_categorical_crossentropy` and early stopping.
- [`requirements.txt`](requirements.txt) — Python dependencies.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run ecg_app.py
```
