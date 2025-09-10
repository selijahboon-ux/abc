import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
import matplotlib.pyplot as plt
from collections import Counter
import numpy as np
import os

# Configs
img_size = 64
batch_size = 32
epochs = 20  # Increased from 5 to 20
data_dir = 'dataset'  # path to your 'drowsy' and 'non-drowsy' folders

# Data preprocessing with augmentation
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),    # augmentation
    transforms.RandomRotation(10),        # augmentation
    transforms.ToTensor(),
])

# Load dataset
dataset = datasets.ImageFolder(root=data_dir, transform=transform)
class_names = dataset.classes  # Should print ['drowsy', 'non-drowsy']
print("Classes:", class_names)

# Check class distribution (very important)
targets = [sample[1] for sample in dataset.samples]
class_counts = Counter(targets)
print("Class distribution:", class_counts)

# Split dataset into training and testing
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_data, test_data = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_data, batch_size=batch_size)

# Define CNN model
class DrowsinessCNN(nn.Module):
    def __init__(self):
        super(DrowsinessCNN, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 14 * 14, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

# Model, loss, optimizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DrowsinessCNN().to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

    # Debug: check outputs on the first batch of the test set   
    model.eval()
    with torch.no_grad():
        sample_inputs, sample_labels = next(iter(test_loader))
        sample_inputs = sample_inputs.to(device)
        outputs = model(sample_inputs)
        preds = (outputs > 0.5).int().cpu().numpy()
        print("Sample outputs (probabilities):", outputs[:5].squeeze().cpu().numpy())
        print("Sample predictions (0=drowsy, 1=non-drowsy):", preds[:5])
        print("Actual labels:", sample_labels[:5].numpy())

# Save model
torch.save(model.state_dict(), 'drowsiness_cnn.pth')
print("Model saved as drowsiness_cnn.pth")
