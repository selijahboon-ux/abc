from deepface import DeepFace
import cv2
import time

reference_img_path = "elijah.jpg"


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not found!")
    exit()

print("Looking for face...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    
    cv2.imshow("Live Face", frame)

   
    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):
        cv2.imwrite("live.jpg", frame)
        print("Image captured. Analyzing...")

        try:
            result = DeepFace.verify(img1_path = reference_img_path,
                                     img2_path = "live.jpg",
                                     model_name = "SFace",
                                     enforce_detection=True)

            print(f"Verified: {result['verified']}")
            print(f"Distance: {result['distance']:.4f}")

            if result['verified']:
                print(" Face Match!")
            else:
                print(" Face Not Match")

        except Exception as e:
            print("Face detection failed:", e)

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
