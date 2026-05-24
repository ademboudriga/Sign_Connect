import os
import torch
import torch_directml
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from model_utils import SignLanguageCNN, actions, sign_map, find_best_match, find_all_matches
from chatbot_service import chatbot_service


# --- CONFIGURATION ---
app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app) # Enable CORS for frontend integration

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset')
MODEL_PATH = 'sign_language_model.pth'

# Load Model on GPU
device = torch_directml.device()
print(f"[*] API loading model on: {torch_directml.device_name(0)}")

input_size = 132 + 63 + 63 
model = SignLanguageCNN(input_size, len(actions))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
model.to(device)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/voice-to-sign-page')
def voice_to_sign_page():
    return render_template('voice_to_sign.html')

@app.route('/sign-to-text-page')
def sign_to_text_page():
    return render_template('sign_to_text.html')

@app.route('/chatbot')
def chatbot_page():
    return render_template('chatbot.html')

@app.route('/api/chat', methods=['POST'])
def api_chat():
    data = request.json
    message = data.get('message', '')
    language = data.get('language', 'ASL')
    
    if not message:
        return jsonify({"error": "No message provided"}), 400
        
    response = chatbot_service.get_response(message, language)
    return jsonify(response)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # Expected data: {"sequence": [[f1...], [f2...], ... [f30]]}
        sequence = np.array(data['sequence']).astype(np.float32)
        
        if sequence.shape != (30, input_size):
            return jsonify({"error": f"Invalid sequence shape: {sequence.shape}"}), 400
            
        # Convert to tensor and prepare for CNN (Batch, Features, Seq)
        input_tensor = torch.tensor(sequence).to(device)
        input_tensor = input_tensor.transpose(0, 1).unsqueeze(0) # (1, Features, 30)
        
        with torch.no_grad():
            res = model(input_tensor)
            probs = torch.softmax(res, dim=1).cpu().numpy()[0]
            idx = np.argmax(probs)
            confidence = float(probs[idx])
            
            return jsonify({
                "action": actions[idx],
                "confidence": confidence,
                "all_probs": {actions[i]: float(probs[i]) for i in range(len(actions))}
            })
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/voice-to-sign', methods=['POST'])
def voice_to_sign():
    data = request.json
    text = data.get('text', '').lower()
    
    # Find ALL matching signs in the phrase
    matches = find_all_matches(text)
    
    if matches:
        videos = [{"video_url": f"/dataset/{m}", "word": m.replace('.mp4', '')} for m in matches]
        return jsonify({"videos": videos})
    
    # Fallback: single match
    match = find_best_match(text)
    if match:
        return jsonify({"videos": [{"video_url": f"/dataset/{match}", "word": match.replace('.mp4', '')}]})
    
    return jsonify({"error": "No sign found for this phrase"}), 404

@app.route('/dataset/<filename>')
def serve_media(filename):
    return send_from_directory(DATASET_PATH, filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5050, debug=False)
