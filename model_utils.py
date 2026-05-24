import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SignLanguageCNN(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SignLanguageCNN, self).__init__()
        # Matches the architecture trained on the GPU RTX 5050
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
        # x shape expected: (batch, features, seq_len)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        attn_in = x.permute(0, 2, 1)
        weights = F.softmax(self.attention(attn_in), dim=1)
        attn_out = torch.sum(attn_in * weights, dim=1)
        logits = self.fc(attn_out)
        return logits

# Actions supported by the trained model
actions = np.array(['hello', 'good morning', 'I m adem', 'i will present', 'our', 'project', 'today'])

# Robust Voice to video mapping (English variations)
sign_map = {
    "hello": "hello.mp4", "hi": "hello.mp4", "hey": "hello.mp4", "hi there": "hello.mp4",
    "good morning": "good morning.mp4", "morning": "good morning.mp4",
    "i am adem": "I m adem.mp4", "im adem": "I m adem.mp4", "i'm adem": "I m adem.mp4",
    "my name is adem": "I m adem.mp4", "name is adem": "I m adem.mp4",
    "i am adam": "I m adem.mp4", "im adam": "I m adem.mp4", "i'm adam": "I m adem.mp4",
    "my name is adam": "I m adem.mp4", "name is adam": "I m adem.mp4",
    "i am aidan": "I m adem.mp4", "i am aiden": "I m adem.mp4",
    "adem": "I m adem.mp4", "adam": "I m adem.mp4", "aiden": "I m adem.mp4",
    "i will present": "i will present.mp4", "i will": "i will present.mp4",
    "will present": "i will present.mp4", "present": "i will present.mp4",
    "our": "our.mp4", "hour": "our.mp4",
    "project": "project.mp4", "proyect": "project.mp4",
    "today": "today.mp4", "to day": "today.mp4"
}

import difflib

def find_best_match(text):
    text = text.lower().strip()
    # 1. Exact match
    if text in sign_map:
        return sign_map[text]
    
    # 2. Key in text
    for key in sign_map:
        if key in text:
            return sign_map[key]
            
    # 3. Fuzzy match
    matches = difflib.get_close_matches(text, sign_map.keys(), n=1, cutoff=0.6)
    if matches:
        return sign_map[matches[0]]
        
    return None

def find_all_matches(text):
    """Find ALL matching signs in a phrase, longest keys first."""
    text = text.lower().strip()
    found = []
    sorted_keys = sorted(sign_map.keys(), key=len, reverse=True)
    
    while True:
        best_key = None
        best_pos = len(text) + 1
        
        for key in sorted_keys:
            pos = text.find(key)
            if pos != -1 and pos < best_pos:
                best_pos = pos
                best_key = key
        
        if best_key:
            video = sign_map[best_key]
            if not found or video != found[-1]:  # avoid duplicates
                found.append(video)
            # blank out the matched portion
            text = text[:best_pos] + ' ' * len(best_key) + text[best_pos + len(best_key):]
        else:
            break
    
    return found
