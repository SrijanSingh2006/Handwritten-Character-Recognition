import os
import io
import base64
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from PIL import Image

app = Flask(__name__)

# --- Load Models ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
char_model_path_keras = os.path.join(BASE_DIR, 'emnist_cnn_model.keras')
char_model_path_h5 = os.path.join(BASE_DIR, 'emnist_cnn_model.h5')

char_model = None
try:
    if os.path.exists(char_model_path_keras):
        char_model = tf.keras.models.load_model(char_model_path_keras)
        print("Loaded EMNIST model successfully.")
    elif os.path.exists(char_model_path_h5):
        char_model = tf.keras.models.load_model(char_model_path_h5)
        print("Loaded EMNIST h5 model successfully.")
    else:
        print("Warning: Neither .keras nor .h5 model files found.")
except Exception as e:
    print(f"Warning: Could not load Character Recognition model: {e}")

def idx_to_char(idx):
    """Map EMNIST byclass index (0-61) to ASCII character."""
    if idx < 10:
        return str(idx)
    elif idx < 36:
        return chr(idx - 10 + ord('A'))
    else:
        return chr(idx - 36 + ord('a'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_character():
    if not char_model:
        return jsonify({'error': 'Character model not loaded.'}), 500
        
    try:
        data = request.json
        img_data = data.get('image', '')
        
        # Strip base64 header if present
        if ',' in img_data:
            img_data = img_data.split(',')[1]
        
        img_bytes = base64.b64decode(img_data)
        image = Image.open(io.BytesIO(img_bytes)).convert('L')
        image = image.resize((28, 28))
        img_array = np.array(image)
        
        # Invert if background is white
        if np.mean(img_array) > 127:
            img_array = 255 - img_array
            
        img_array = img_array / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)
        
        prediction = char_model.predict(img_array, verbose=0)
        probs = prediction[0]
        
        # Top 3 predictions
        top3_indices = np.argsort(probs)[::-1][:3]
        top3 = [{'char': idx_to_char(int(i)), 'prob': float(probs[i])} for i in top3_indices]
        
        prediction_idx = int(top3_indices[0])
        predicted_char = idx_to_char(prediction_idx)
        confidence = float(probs[prediction_idx])
        
        return jsonify({
            'prediction': predicted_char,
            'confidence': confidence,
            'top3': top3
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5003)
