import cv2
import numpy

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
mask = cv2.imread(r"C:\Users\ayaan\OneDrive\Desktop\AI Face Filter\mask.png", cv2.IMREAD_UNCHANGED)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x,y,w,h) in faces:
        gw = int(w*1.35)
        x1 = max(x-25, 0)
        x2 = min(x1 + gw, frame.shape[1])
        gw = x2-x1
        gh = int((mask.shape[0] * gw / mask.shape[1])*0.9)
        y1 = max(y + int(h * 0.45), 0)
        y2 = min(y1 + gh, frame.shape[0])
        gh = y2 - y1

        resized = cv2.resize(mask, (gw, gh))
        alpha = resized[:,:,3]/255.0
        for c in range(3):
            frame[y1:y2, x1:x2, c] = (alpha*resized[:,:,c] + (1-alpha)*frame[y1:y2, x1:x2, c])

    cv2.imshow("mask", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
