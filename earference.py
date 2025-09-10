import cv2
import torch
import numpy as np
import mediapipe as mp
from collections import deque
from learningModels.ear_Model import EARLSTM  # Ensure this exists

# Load LSTM model
model = EARLSTM()
model.load_state_dict(torch.load("ear_lstm_model.pth", map_location=torch.device('cpu')))
model.eval()

# Constants
SEQ_LENGTH = 30
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# EAR computation
def calculate_ear(landmarks, eye_indices):
    p = [landmarks[i] for i in eye_indices]
    A = np.linalg.norm(np.array(p[1]) - np.array(p[5]))
    B = np.linalg.norm(np.array(p[2]) - np.array(p[4]))
    C = np.linalg.norm(np.array(p[0]) - np.array(p[3]))
    ear = (A + B) / (2.0 * C)
    return ear

# Mediapipe setup
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# EAR sequence storage
ear_sequence = deque(maxlen=SEQ_LENGTH)

# OpenCV setup
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

print("[INFO] Starting real-time EAR + FaceMesh inference...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape
            landmarks = [(int(pt.x * w), int(pt.y * h)) for pt in face_landmarks.landmark]

            # Calculate EAR
            left_ear = calculate_ear(landmarks, LEFT_EYE)
            right_ear = calculate_ear(landmarks, RIGHT_EYE)
            avg_ear = (left_ear + right_ear) / 2.0

            ear_sequence.append([avg_ear])  # shape: (SEQ_LENGTH, 1)

            # Draw FaceMesh on frame
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
            )
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
            )

            # Predict if sequence is full
            if len(ear_sequence) == SEQ_LENGTH:
                input_seq = torch.tensor([ear_sequence], dtype=torch.float32)
                with torch.no_grad():
                    output = model(input_seq)
                    prediction = (output.item() > 0.5)

                label = "Drowsy" if prediction else "Awake"
                color = (0, 0, 255) if prediction else (0, 255, 0)
                cv2.putText(frame, f"Status: {label}", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            else:
                cv2.putText(frame, f"Collecting EAR: {len(ear_sequence)}/{SEQ_LENGTH}",
                            (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)

    cv2.imshow("Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
