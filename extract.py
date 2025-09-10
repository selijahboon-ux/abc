import cv2
import mediapipe as mp
import json


mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)


image = cv2.imread("images/elay.jpg")
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
results = face_mesh.process(rgb_image)


LEFT_EYE = [33, 133, 160, 159, 158, 157, 173, 246]
RIGHT_EYE = [362, 263, 387, 386, 385, 384, 398, 466]

eye_landmarks = {"left_eye": [], "right_eye": []}

if results.multi_face_landmarks:
    landmarks = results.multi_face_landmarks[0].landmark
    for idx in LEFT_EYE:
        lm = landmarks[idx]
        eye_landmarks["left_eye"].append({"x": lm.x, "y": lm.y, "z": lm.z})
    for idx in RIGHT_EYE:
        lm = landmarks[idx]
        eye_landmarks["right_eye"].append({"x": lm.x, "y": lm.y, "z": lm.z})

    
    with open("eye_landmarks.json", "w") as f:
        json.dump(eye_landmarks, f, indent=2)

    print("Eye landmarks extracted and saved.")
else:
    print("No face detected.")

face_mesh.close()
