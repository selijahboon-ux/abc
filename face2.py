import cv2 as c
import mediapipe as mp
import math as m
import numpy as np
import pyttsx3 as tts

engine = tts.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.1)

engine.say("Please look at the camera for the pre-drive evaluation")
engine.runAndWait()



mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def HTE(rotation_matrix):
    x = m.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
    y = m.atan2(-rotation_matrix[2, 0], m.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2))
    z = m.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    return np.array([x, y, z]) * 180 / m.pi

def normalize_landmarks(vector):
    vector -= np.mean(vector)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector

def face_recognition():
    return



image = c.imread("jah.jpg")
img_gray = c.cvtColor(image, c.COLOR_BGR2GRAY)
img_RGB = c.cvtColor(img_gray, c.COLOR_GRAY2RGB)


results = face_mesh.process(img_RGB)
if not results.multi_face_landmarks:
    print("NO Face Found")
    exit()


img_landmarks = results.multi_face_landmarks[0]
img_vector = np.array([(lm.x, lm.y) for lm in img_landmarks.landmark]).flatten()




img_vector = normalize_landmarks(img_vector)


cap = c.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera Not Found")
    exit()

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
           
            live_vector = np.array([(lm.x, lm.y) for lm in face_landmarks.landmark]).flatten()
            live_vector = normalize_landmarks(live_vector)
            dist = np.linalg.norm(live_vector - img_vector)
            name = "Elay" if dist < 0.6 else "Unknown"
            # Get frame height
            frame_height, frame_width = frame.shape[:2]

            # Set bottom-left position
            x_position = 20
            y_position = frame_height - 20  # 20px from the bottom

            # Put the name text at the bottom-left
            c.putText(frame, name, (x_position, y_position), c.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            h, w = frame.shape[:2]
            for lm in face_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                c.circle(frame, (x, y), 1, (0, 255, 0), -1)
    
    # Define real-world 3D coordinates of key facial points
    face_coordination_in_real_world = np.array([
        [285, 528, 200],
        [285, 371, 152],
        [197, 574, 128],
        [173, 425, 108],
        [360, 574, 128],
        [391, 425, 108]
    ], dtype=np.float64)

    h, w, _ = frame.shape
    face_coordination_in_image = []

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            for idx, lm in enumerate(face_landmarks.landmark):
                if idx in [1, 9, 57, 130, 287, 359]:
                    x, y = int(lm.x * w), int(lm.y * h)
                    face_coordination_in_image.append([x, y])

            face_coordination_in_image = np.array(face_coordination_in_image, dtype=np.float64)

            # Camera matrix
            focal_length = 1 * w
            cam_matrix = np.array([
                [focal_length, 0, w / 2],
                [0, focal_length, h / 2],
                [0, 0, 1]
            ])

            # Distance (distortion) matrix
            dist_matrix = np.zeros((4, 1), dtype=np.float64)

            # SolvePnP to get rotation vector
            ret, rotation_vec, translation_vec = c.solvePnP(
                face_coordination_in_real_world,
                face_coordination_in_image,
                cam_matrix,
                dist_matrix
            )

            # Convert rotation vector to matrix
            rotation_matrix, _ = c.Rodrigues(rotation_vec)
            result = HTE(rotation_matrix)

            # Display pitch, yaw, roll
            for i, info in enumerate(zip(('pitch', 'yaw', 'roll'), result)):
                k, v = info
                text = f'{k}: {int(v)}'
                c.putText(frame, text, (20, i * 30 + 20),
                          c.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 3)

            # Check if user is not looking forward
            pitch, yaw, roll = result
           # Adjusted thresholds to allow bowing
            pitch_min = -20   # allow looking down slightly
            pitch_max = 15    # slight up
            yaw_max = 10      # left-right
            roll_max = 10     # side tilt

            if pitch < pitch_min or pitch > pitch_max or abs(yaw) > yaw_max or abs(roll) > roll_max:

                c.putText(frame, "Please look forward", (20, 130),
                          c.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Show the result
    c.imshow("FaceRecognition", frame)

    if c.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
c.destroyAllWindows()
