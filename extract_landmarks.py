import cv2
import numpy as np
import os
import random
from mediapipe.python.solutions import holistic as mp_holistic
from mediapipe.python.solutions import drawing_utils as mp_drawing

# --- CONFIGURATION ---
DATA_PATH = os.path.join(os.getcwd(), 'MP_Data') 
actions = np.array(['hello', 'good morning', 'I m adem', 'i will present', 'our', 'project', 'today'])
no_sequences = 100 # Increased for better Attention training
sequence_length = 30
dataset_path = r'C:\Users\boudr\OneDrive\Desktop\deaf\dataset'

# --- UTILS ---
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

def augment_landmarks(window):
    """
    Applies spatial and temporal augmentation to a sequence.
    """
    augmented_window = []
    
    # Random zoom factor (0.9 to 1.1)
    zoom = random.uniform(0.9, 1.1)
    # Random shift (-0.05 to 0.05)
    shift_x = random.uniform(-0.05, 0.05)
    shift_y = random.uniform(-0.05, 0.05)
    
    for keypoints in window:
        # Reshape to easily manipulate coordinates
        # Landmarks are [x, y, z, (v)]
        kp = keypoints.copy()
        
        # Apply shift and zoom to x, y dimensions
        # Note: landmarks are stored as a flat array [pose... lh... rh...]
        # We'll just apply it globally which is safe for normalized landmarks
        for i in range(0, len(kp), 3): # Most are 3 indices (x, y, z)
            kp[i] = (kp[i] * zoom) + shift_x
            if i + 1 < len(kp):
                kp[i+1] = (kp[i+1] * zoom) + shift_y
        
        # Add subtle noise
        noise = np.random.normal(0, 0.002, kp.shape)
        augmented_window.append(kp + noise)
        
    return augmented_window

# --- MAIN EXTRACTION ---
# Create folders
for action in actions: 
    for sequence in range(no_sequences):
        try: os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except: pass

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    for action in actions:
        video_file = os.path.join(dataset_path, f"{action}.mp4")
        if not os.path.exists(video_file):
            print(f"Skipping {action}, file not found")
            continue
            
        print(f"Extracting {action}...")
        cap = cv2.VideoCapture(video_file)
        all_frames_landmarks = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            _, results = mediapipe_detection(frame, holistic)
            all_frames_landmarks.append(extract_keypoints(results))
        cap.release()
        
        total_frames = len(all_frames_landmarks)
        if total_frames < sequence_length:
            while len(all_frames_landmarks) < sequence_length:
                all_frames_landmarks.append(all_frames_landmarks[-1])
            total_frames = len(all_frames_landmarks)
            
        # Generation
        for sequence in range(no_sequences):
            # 1. Temporal sampling (Regular, Slow, or Fast)
            speed = random.choice(['normal', 'fast', 'slow'])
            
            if speed == 'fast' and total_frames > sequence_length * 1.5:
                # Skip every other frame
                indices = np.linspace(0, total_frames - 1, int(sequence_length * 1.5), dtype=int)
                new_all = [all_frames_landmarks[i] for i in indices]
                start_idx = random.randint(0, len(new_all) - sequence_length)
                window = new_all[start_idx : start_idx + sequence_length]
            elif speed == 'slow':
                # Repeat frames
                indices = np.linspace(0, total_frames - 1, int(sequence_length // 1.5), dtype=int)
                new_all = [all_frames_landmarks[i] for i in indices]
                while len(new_all) < sequence_length:
                    new_all.append(new_all[-1]) # Padding if necessary
                window = new_all[:sequence_length]
            else:
                # Normal window
                start_idx = random.randint(0, total_frames - sequence_length)
                window = all_frames_landmarks[start_idx : start_idx + sequence_length]
            
            # 2. Spatial Augmentation
            if sequence > 0: # Keep sequence 0 as clear data
                window = augment_landmarks(window)
            
            # 3. Save
            for frame_num, keypoints in enumerate(window):
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                np.save(npy_path, keypoints)
                
        print(f"Done {action}")

print("Dataset ready.")
