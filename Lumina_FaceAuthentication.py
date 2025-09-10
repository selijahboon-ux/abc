import cv2 as c
import mediapipe as mp
import math as m
import numpy as np
import pyttsx3 as tts

# Text-to-Speech engine setup
engine = tts.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.1)

engine.say("Please look at the camera for the pre-drive evaluation")
engine.runAndWait()

# MediaPipe Face Mesh initialization
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Head pose estimation function
def HTE(rotation_matrix):
    x = m.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
    y = m.atan2(-rotation_matrix[2, 0], m.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2))
    z = m.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    return np.array([x, y, z]) * 180 / m.pi

# Load reference image
image = c.imread("chaz.jpg")
img_gray = c.cvtColor(image, c.COLOR_BGR2GRAY)
img_RGB = c.cvtColor(img_gray, c.COLOR_GRAY2RGB)

# Extract facial landmarks from the image
results = face_mesh.process(img_RGB)
if not results.multi_face_landmarks:
    print("NO Face Found")
    exit()

img_landmarks = results.multi_face_landmarks[0]
img_vector = np.array([(lm.x, lm.y) for lm in img_landmarks.landmark]).flatten()

# Normalize function
def normalize_landmarks(vector):
    vector -= np.mean(vector)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector

img_vector = normalize_landmarks(img_vector)

# Video capture setup
cap = c.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera Not Found")
    exit()

# Flags
ready_for_recognition = False
recognized = False

# Start video loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray_frame = c.cvtColor(frame, c.COLOR_BGR2GRAY)
    rgb_frame = c.cvtColor(gray_frame, c.COLOR_GRAY2RGB)
    results = face_mesh.process(rgb_frame)

    h, w = frame.shape[:2]
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # Head pose estimation
            face_coordination_in_real_world = np.array([
                [285, 528, 200],
                [285, 371, 152],
                [197, 574, 128],
                [173, 425, 108],
                [360, 574, 128],
                [391, 425, 108]
            ], dtype=np.float64)

            face_coordination_in_image = []
            for idx, lm in enumerate(face_landmarks.landmark):
                if idx in [1, 9, 57, 130, 287, 359]:
                    x, y = int(lm.x * w), int(lm.y * h)
                    face_coordination_in_image.append([x, y])

            if len(face_coordination_in_image) == 6:
                face_coordination_in_image = np.array(face_coordination_in_image, dtype=np.float64)

                focal_length = 1 * w
                cam_matrix = np.array([
                    [focal_length, 0, w / 2],
                    [0, focal_length, h / 2],
                    [0, 0, 1]
                ])
                dist_matrix = np.zeros((4, 1), dtype=np.float64)

                success, rotation_vec, translation_vec = c.solvePnP(
                    face_coordination_in_real_world,
                    face_coordination_in_image,
                    cam_matrix,
                    dist_matrix
                )

                if success:
                    rotation_matrix, _ = c.Rodrigues(rotation_vec)
                    result = HTE(rotation_matrix)
                    pitch, yaw, roll = result

                    for i, info in enumerate(zip(('pitch', 'yaw', 'roll'), result)):
                        c.putText(frame, f'{info[0]}: {int(info[1])}', (20, i * 30 + 20),
                                  c.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    
                    pitch_min, pitch_max = -20, 15
                    yaw_max, roll_max = 10, 10

                    if pitch_min <= pitch <= pitch_max and abs(yaw) <= yaw_max and abs(roll) <= roll_max:
                        c.putText(frame, "Looking Forward", (20, 130), c.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        
                        if not ready_for_recognition:
                            engine.say("Thank you. Recognition in progress.")
                            engine.runAndWait()
                            ready_for_recognition = True

                        if ready_for_recognition and not recognized:
                            live_vector = np.array([(lm.x, lm.y) for lm in face_landmarks.landmark]).flatten()
                            live_vector = normalize_landmarks(live_vector)
                            dist = np.linalg.norm(live_vector - img_vector)
                            name = "Elay" if dist < 0.3 else "Unknown"


                            frame_height, frame_width = frame.shape[:2]
                            c.putText(frame, name, (20, frame_height - 20),
                                      c.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                            recognized = True

                            engine.say("Identity confirmed. Welcome")
                            engine.runAndWait()
                        else:
                            name = "Unknown"
                            if not recognized:
                                engine.say("Identity invalid. Please try again.")
                                engine.runAndWait()
                                recognized = True 
                    else:
                        c.putText(frame, "Please look forward", (20, 130),
                                  c.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    c.imshow("FaceRecognition", frame)

    if c.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
c.destroyAllWindows()
