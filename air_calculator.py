import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector
from tensorflow.keras.models import load_model

# Load model
model = load_model("model.h5")

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Detector
detector = HandDetector(detectionCon=0.8, maxHands=1)

# Variables
drawPoints = []
equation = ""

# Labels for classes: 0–9 digits, 10 = '+', 11 = '-', 12 = '*', 13 = '/', 14 = 'C', 15 = '='
labels = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', '-', '*', '/', 'C', '=']

def evaluate_expression(expr):
    try:
        result = str(eval(expr))
        return result
    except:
        return "Error"

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    hands, img = detector.findHands(img, flipType=False)

    if hands:
        lmList = hands[0]["lmList"]  # List of 21 landmark points
        fingers = detector.fingersUp(hands[0])

        cx, cy = lmList[8][0], lmList[8][1]  # Index finger tip

        # Drawing Mode: Only Index finger up
        if fingers == [0, 1, 0, 0, 0]:
            drawPoints.append((cx, cy))
            cv2.circle(img, (cx, cy), 10, (255, 0, 0), cv2.FILLED)

        # Prediction Mode: Index + Middle up
        elif fingers == [0, 1, 1, 0, 0] and drawPoints:
            x_min = min([pt[0] for pt in drawPoints])
            y_min = min([pt[1] for pt in drawPoints])
            x_max = max([pt[0] for pt in drawPoints])
            y_max = max([pt[1] for pt in drawPoints])

            if x_max - x_min > 20 and y_max - y_min > 20:
                roi = img[y_min:y_max, x_min:x_max]
                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                roi_resized = cv2.resize(roi_gray, (28, 28))
                roi_normalized = roi_resized / 255.0
                roi_input = roi_normalized.reshape(1, 28, 28, 1)

                pred = model.predict(roi_input)
                class_index = np.argmax(pred)
                predicted_label = labels[class_index]

                if predicted_label == 'C':
                    equation = ""
                elif predicted_label == '=':
                    equation = evaluate_expression(equation)
                else:
                    equation += predicted_label

            drawPoints = []

        # Clear screen with Fist
        elif fingers == [0, 0, 0, 0, 0]:
            drawPoints = []

    # Draw existing trail
    for point in drawPoints:
        cv2.circle(img, point, 5, (0, 255, 0), cv2.FILLED)

    # Show equation
    cv2.rectangle(img, (50, 500), (1200, 600), (255, 255, 255), cv2.FILLED)
    cv2.putText(img, equation, (60, 570), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)

    cv2.imshow("Air Calculator", img)
    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
