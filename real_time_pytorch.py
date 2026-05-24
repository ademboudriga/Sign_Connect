import cv2
import numpy as np
import os
import torch
import torch_directml
import torch.nn as nn
from mediapipe.python.solutions import holistic as mp_holistic
from mediapipe.python.solutions import drawing_utils as mp_drawing

# Model Definition (MUST MATCH train_pytorch.py)
class SignLanguageLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(SignLanguageLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

# Configuration
actions = np.array(['hello', 'good morning', 'I m adem', 'i will present', 'our', 'project', 'today'])
sequence_length = 30
input_size = 132 + 63 + 63 # pose (33*4) + lh (21*3) + rh (21*3) 

# Load Model
model = SignLanguageLSTM(input_size, 64, 2, len(actions))
model.load_state_dict(torch.load('sign_language_model.pth', map_location=torch.device('cpu')))
model.eval()
device = torch.device('cpu') # Force CPU for RTX 50-series for now
print(f"Inference on: {device}")
model.to(device)

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, lh, rh])

# Detection Variables
sequence = []
sentence = []
predictions = []
threshold = 0.7

cap = cv2.VideoCapture(0)
# Set holistic model
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        image, results = mediapipe_detection(frame, holistic)
        
        # 2. Prediction logic
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:] # Keep last 30 frames

        if len(sequence) == 30:
            input_data = torch.tensor(np.expand_dims(sequence, axis=0)).float().to(device)
            res = model(input_data)
            probabilities = torch.softmax(res, dim=1).detach().cpu().numpy()[0]
            prediction_idx = np.argmax(probabilities)
            
            # 3. Viz logic
            if probabilities[prediction_idx] > threshold:
                if len(sentence) > 0:
                    if actions[prediction_idx] != sentence[-1]:
                        sentence.append(actions[prediction_idx])
                else:
                    sentence.append(actions[prediction_idx])

            if len(sentence) > 5:
                sentence = sentence[-5:]

        # Viz overlay
        cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(sentence), (3,30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Show to screen
        cv2.imshow('OpenCV Feed - Sign Language Recognition', image)

        # Break gracefully
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
