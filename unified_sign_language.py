import cv2
import numpy as np
import os
import torch
import torch_directml
import torch.nn as nn
import torch.nn.functional as F
import threading
import queue
import speech_recognition as sr
import difflib
from mediapipe.python.solutions import holistic as mp_holistic
from mediapipe.python.solutions import drawing_utils as mp_drawing

# --- 1. Model Definition (Must match train_pytorch.py) ---
class SignLanguageCNN(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SignLanguageCNN, self).__init__()
        self.conv1 = nn.Conv1d(input_size, 128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.conv3 = nn.Conv1d(256, 128, kernel_size=3, padding=1)
        self.attention = nn.Linear(128, 1)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: (batch, features, seq_len)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        attn_in = x.permute(0, 2, 1)
        weights = F.softmax(self.attention(attn_in), dim=1)
        attn_out = torch.sum(attn_in * weights, dim=1)
        logits = self.fc(attn_out)
        return logits

# --- 2. Initialization ---
actions = np.array(['hello', 'good morning', 'I m adem', 'i will present', 'our', 'project', 'today'])
dataset_path = r'C:\Users\boudr\OneDrive\Desktop\deaf\dataset'
device = torch_directml.device()
print(f"[*] INFERENCE ON GPU: {torch_directml.device_name(0)}")

# Loaded model
input_size = 132 + 63 + 63 
model = SignLanguageCNN(input_size, len(actions))
model.load_state_dict(torch.load('sign_language_model.pth', map_location=device))
model.eval()
model.to(device)

# Voice Mapping
sign_map = {
    "hello": "hello.mp4", "hallo": "hello.mp4", "hi": "hello.mp4", "hey": "hello.mp4",
    "good morning": "good morning.mp4", "morning": "good morning.mp4",
    "i am adem": "I m adem.mp4", "im adem": "I m adem.mp4", "adem": "I m adem.mp4", "adam": "I m adem.mp4",
    "i am": "I m adem.mp4", "i m": "I m adem.mp4",
    "i will": "i will present.mp4", "i will present": "i will present.mp4", "will": "i will present.mp4",
    "our": "our.mp4", "project": "project.mp4", "today": "today.mp4"
}

# --- 3. Speech Thread ---
voice_queue = queue.Queue()
def voice_listener():
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 250
    recognizer.pause_threshold = 1.0
    mic = sr.Microphone()
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=1.0)
    while True:
        try:
            with mic as source:
                audio = recognizer.listen(source, timeout=None, phrase_time_limit=4)
            transcript = recognizer.recognize_google(audio).lower()
            print(f"DEBUG VOICE: '{transcript}'")
            for key in sign_map:
                if key in transcript:
                    voice_queue.put(sign_map[key])
                    break
        except: pass

threading.Thread(target=voice_listener, daemon=True).start()

# --- 5. Detection Variables ---
sequence = []
sentence = []
current_phrase = [] # Buffer for current active phrase
predictions = []
threshold = 0.8
neutral_counter = 0 # To detect when user stops signing
pause_threshold = 25 # Number of neutral frames to finalize a phrase
pip_cap = None

cap = cv2.VideoCapture(0)
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        h, w, _ = frame.shape
        
        # Color Conversion & Tracking
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Drawing landmarks for visual feedback
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # Extraction for movement check
        lh_detected = results.left_hand_landmarks is not None
        rh_detected = results.right_hand_landmarks is not None
        
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if lh_detected else np.zeros(21*3)
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if rh_detected else np.zeros(21*3)
        
        sequence.append(np.concatenate([pose, lh, rh]))
        sequence = sequence[-30:]

        # --- SMART GATE: Only predict if hands are visible AND moving ---
        if len(sequence) == 30 and (lh_detected or rh_detected):
            # Check for movement: variance across the sequence
            # If the hands are static (user just holding them), ignore
            movement = np.std(sequence[-15:], axis=0).mean()
            
            if movement > 0.005: # Movement threshold
                input_tensor = torch.tensor(np.array(sequence)).float().to(device)
                input_tensor = input_tensor.transpose(0, 1).unsqueeze(0)
                
                with torch.no_grad():
                    res = model(input_tensor)
                    probs = torch.softmax(res, dim=1).cpu().numpy()[0]
                    idx = np.argmax(probs)
                    
                    # Higher threshold for better stability
                    if probs[idx] > 0.9: 
                        action = actions[idx]
                        neutral_counter = 0 
                        if not current_phrase: sentence = [] 
                        if not current_phrase or (action != current_phrase[-1]):
                            current_phrase.append(action)
                            sequence = sequence[-10:] # Debounce
                    else:
                        neutral_counter += 1
            else:
                neutral_counter += 1 # Static hands = neutral
        else:
            neutral_counter += 1 # No hands = neutral

            # If the user has been "neutral" for long enough, finalize the phrase
            if neutral_counter > pause_threshold:
                if current_phrase:
                    # Move current phrase to history (sentence)
                    completed_phrase = " ".join(current_phrase).capitalize()
                    sentence = [completed_phrase] # Focus on latest logical phrase
                    current_phrase = [] 
                    print(f"DEBUG: Finalized phrase -> {completed_phrase}")
                neutral_counter = 0

        # PiP Overlay
        if not voice_queue.empty() and pip_cap is None:
            vid = voice_queue.get()
            v_path = os.path.join(dataset_path, vid)
            if os.path.exists(v_path): pip_cap = cv2.VideoCapture(v_path)

        if pip_cap is not None:
            v_ret, v_frame = pip_cap.read()
            if v_ret:
                pip_w, pip_h = 160, 120
                v_frame = cv2.resize(v_frame, (pip_w, pip_h))
                cv2.rectangle(v_frame, (0,0), (pip_w, pip_h), (0, 255, 0), 2)
                image[10:10+pip_h, w-170:w-10] = v_frame
            else:
                pip_cap.release(); pip_cap = None

        # UI - Modern Cinema Overlay (Semi-transparent)
        overlay = image.copy()
        cv2.rectangle(overlay, (0,0), (w, 80), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
        
        display_text = ""
        color = (255, 255, 255)
        if current_phrase:
            display_text = "Pending: " + " ".join(current_phrase)
        elif sentence:
            display_text = sentence[0]
            color = (0, 255, 0) # Green for final phrase
            
        # Automatic Font Scaling
        font_scale = 1.0
        thickness = 2
        text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        while text_size[0] > w - 40 and font_scale > 0.4:
            font_scale -= 0.1
            text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            
        text_x = (w - text_size[0]) // 2
        cv2.putText(image, display_text, (text_x, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
        
        cv2.imshow('Unified Hub - Professional AI', image)
        if cv2.waitKey(10) & 0xFF == ord('q'): break

    cap.release(); cv2.destroyAllWindows()
