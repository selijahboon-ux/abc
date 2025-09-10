import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import classification_report
import os

# ========== CONFIG ==========
CSV_FILE = "C:/Users/elija/OneDrive/Desktop/Snake/eye.csv"  # Update path as needed
SEQ_LENGTH = 30
EPOCHS = 15
BATCH_SIZE = 16

# ========== LOAD CSV AND BUILD SEQUENCES ==========
def load_ear_sequences(csv_file, seq_len=30):
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"[ERROR] CSV file not found: {csv_file}")
    
    df = pd.read_csv(csv_file)

    # Assuming each row is one EAR value
    if df.shape[1] > 1:
        ear_values = df.iloc[:, 0].values  # use first column
    else:
        ear_values = df.values.flatten()

    sequences = []
    labels = []  # dummy label 0 for all

    for i in range(0, len(ear_values) - seq_len + 1, seq_len):
        seq = ear_values[i:i + seq_len]
        if len(seq) == seq_len:
            sequences.append([[v] for v in seq])  # shape: (seq_len, 1)
            labels.append(0)  # label is dummy here

    return np.array(sequences), np.array(labels)

# ========== LSTM MODEL ==========
class EARLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, output_size=1):
        super(EARLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        x = self.fc1(hn.squeeze(0))
        x = self.fc2(x)
        return self.sigmoid(x)

# ========== TRAIN FUNCTION ==========
def train_lstm_model(X, y, epochs=15, batch_size=16):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(X_tensor, y_tensor)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = EARLSTM().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    # ========== EVALUATION ==========
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = (outputs.cpu().numpy() > 0.5).astype(int)
            all_preds.extend(preds)
            all_labels.extend(targets.numpy())

    print("\n[INFO] Classification Report (dummy labels used):")
    print(classification_report(all_labels, all_preds, digits=4))

    torch.save(model.state_dict(), "ear_lstm_model.pth")
    print("[INFO] Model saved to ear_lstm_model.pth")

# ========== MAIN ==========
if __name__ == "__main__":
    print("[INFO] Loading sequences from CSV...")
    X, y = load_ear_sequences(CSV_FILE, seq_len=SEQ_LENGTH)
    print(f"[INFO] Loaded {len(X)} sequences of EAR")

    train_lstm_model(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE)
