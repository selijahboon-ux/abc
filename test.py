import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms

# Configuration
img_size = 64
model_path = 'drowsiness_cnn.pth'
class_names = ['drowsy', 'non-drowsy']

# Define the CNN model architecture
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

# Transform for preprocessing frames
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
])

# Load the trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DrowsinessCNN().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting webcam. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Optional: define a region of interest (ROI)
    roi = cv2.resize(frame, (img_size, img_size))
    input_tensor = transform(roi).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probability = output.item()
        prediction = 1 if probability > 0.5 else 0
        label = f"{class_names[prediction]} ({probability:.2f})"

    # Display the prediction
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0) if prediction == 1 else (0, 0, 255), 2)
    cv2.imshow('Drowsiness Detection', frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
