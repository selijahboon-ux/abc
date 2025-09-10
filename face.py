import cv2 as cv
import mediapipe as mp
import numpy as np


mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)


image = cv.imread("jah.jpg")
gray_el = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
rgb_el = cv.cvtColor(gray_el, cv.COLOR_GRAY2RGB)


results = face_mesh.process(rgb_el)
if not results.multi_face_landmarks:
    print("No face found in jah.jpg")
    exit()


elay_landmarks = results.multi_face_landmarks[0]
elay_vector = np.array([(lm.x, lm.y) for lm in elay_landmarks.landmark]).flatten()


def normalize_landmarks(vector):
    vector -= np.mean(vector)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector

elay_vector = normalize_landmarks(elay_vector)


face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False)
cap = cv.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)  
    rgb_frame = cv.cvtColor(gray_frame, cv.COLOR_GRAY2RGB)

    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
           
            live_vector = np.array([(lm.x, lm.y) for lm in face_landmarks.landmark]).flatten()
            live_vector = normalize_landmarks(live_vector)

            
            dist = np.linalg.norm(live_vector - elay_vector)

            name = "Elay" if dist < 0.6 else "Unknown"
            print(f"Distance: {dist:.3f} → Match: {name}")

           
            h, w = frame.shape[:2]
            for lm in face_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                cv.circle(frame, (x, y), 1, (0, 255, 0), -1)

            cv.putText(frame, name, (30, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv.imshow("Face Match", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
