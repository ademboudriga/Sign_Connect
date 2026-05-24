import os
import numpy as np
import torch
import torch_directml
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

# --- 1. CONFIGURATION ---
DATA_PATH = os.path.join(os.getcwd(), 'MP_Data') 
actions = np.array(['hello', 'good morning', 'I m adem', 'i will present', 'our', 'project', 'today'])
no_sequences = 100 
sequence_length = 30
device = torch_directml.device()
print(f"[*] TRAINING ON GPU (DirectML): {torch_directml.device_name(0)}")

# --- 2. DATA PREPARATION ---
label_map = {label:num for num, label in enumerate(actions)}
sequences, labels = [], []
print("[*] Loading data...")
for action in actions:
    for sequence in range(no_sequences):
        window = []
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences).astype(np.float32) # (N, 30, Features)
y = np.array(labels).astype(np.int64)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# PyTorch Conv1d expects (Batch, Features, Seq_Len)
X_train = np.transpose(X_train, (0, 2, 1))
X_test = np.transpose(X_test, (0, 2, 1))

X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train)
X_test_t = torch.tensor(X_test)
y_test_t = torch.tensor(y_test)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# --- 3. MODEL ARCHITECTURE: Conv1D + Attention ---
class SignLanguageCNN(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SignLanguageCNN, self).__init__()
        
        # Initial Convolution to process features across time
        self.conv1 = nn.Conv1d(input_size, 128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2) # Halves temp resolution
        
        self.conv3 = nn.Conv1d(256, 128, kernel_size=3, padding=1)
        
        # Attention Layer
        self.attention = nn.Linear(128, 1)
        
        # Classification
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x shape: (batch, features, seq_len)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        
        x = F.relu(self.conv3(x))
        # x shape: (batch, 128, seq_len/2)
        
        # Attention mechanism
        # Permute for linear layer: (batch, seq_len/2, 128)
        attn_in = x.permute(0, 2, 1)
        weights = F.softmax(self.attention(attn_in), dim=1)
        attn_out = torch.sum(attn_in * weights, dim=1)
        
        logits = self.fc(attn_out)
        return logits

# --- 4. TRAINING LOGIC ---
input_size = X.shape[2] 
model = SignLanguageCNN(input_size, len(actions))
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

num_epochs = 150
best_acc = 0

print("[*] Starting GPU Training...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    # Eval every 5 epochs
    if (epoch+1) % 5 == 0:
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_t.to(device))
            _, predicted = torch.max(test_outputs, 1)
            acc = (predicted == y_test_t.to(device)).sum().item() / y_test_t.size(0)
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}, Test Acc: {acc*100:.1f}%")
            
            scheduler.step(acc)
            
            if acc >= best_acc:
                best_acc = acc
                torch.save(model.state_dict(), 'sign_language_model.pth')

print(f"[*] Training Complete! Best Accuracy: {best_acc*100:.1f}%")
