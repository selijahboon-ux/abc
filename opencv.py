import cv2 as c

cap = c.VideoCapture(0)

if not cap.isOpened():
    print("ERROR")
    exit()
    
while True:
    ret, frame = cap.read()
    if not ret:
        break
    c.imshow("nice",frame)
    
    if c.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
c.destroyAllWindows()