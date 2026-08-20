# Task 3 — Handwritten Character Recognition ✍️

> **CodeAlpha Machine Learning Internship — Task 3**

A deep learning web application that recognizes **handwritten characters** (A-Z, a-z, 0-9) in real time using a CNN trained on the **EMNIST Byclass** dataset. Draw any character on the canvas and the AI predicts it instantly with a confidence breakdown.

---

## 🚀 Features
- **Deep CNN** with 3 convolutional blocks (64 → 128 → 256 filters)
- Trained on **100,000 EMNIST images** across **62 character classes**
- **Data augmentation** (rotation, shift, zoom) for better generalization
- Shows **Top-3 predictions** with probability bars
- Animated "Neural Ink" UI with particle effects and neon styling
- Touch-screen compatible drawing canvas

## 📊 Model Performance
| Metric | Score |
|--------|-------|
| Test Accuracy | ~88-92% |
| Classes | 62 (0-9, A-Z, a-z) |
| Dataset | EMNIST Byclass |

## 🗂️ Project Structure
```
Task_3_Handwritten_Character_Recognition/
├── app.py                      # Flask web server
├── character_recognition.py    # CNN training script
├── requirements.txt            # Python dependencies
├── templates/
│   └── index.html              # Frontend drawing UI
└── README.md
```
> After training, `emnist_cnn_model.keras` is generated (excluded from git due to size).

## 🛠️ Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (downloads EMNIST dataset automatically)
```bash
python character_recognition.py
```
> ⚠️ First run downloads ~535 MB of EMNIST data. Training takes ~15-30 minutes.
> Make sure you have at least **2 GB free disk space** and change `data_dir` in the script if your C: drive is full.

### 3. Start the web server
```bash
python app.py
```

### 4. Open in browser
```
http://127.0.0.1:5003
```

## 🔌 API Reference
**POST** `/predict`
```json
{
  "image": "<base64-encoded-PNG>"
}
```
**Response:**
```json
{
  "prediction": "A",
  "confidence": 0.94,
  "top3": [
    {"char": "A", "prob": 0.94},
    {"char": "a", "prob": 0.04},
    {"char": "4", "prob": 0.02}
  ]
}
```
