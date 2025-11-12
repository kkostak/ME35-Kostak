import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import turtle
import time
import random

# MediaPipe Initialnization Stuff
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

MODEL_PATH = '/Users/katiekostak/Desktop/school/ME35/gesture_recognizer.task'
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.GestureRecognizerOptions(base_options=base_options)
recognizer = vision.GestureRecognizer.create_from_options(options)

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip frame for mirror effect
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Hand landmarks (for drawing)
        results = hands.process(rgb_frame)

        # Gesture recognition
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        gesture_result = recognizer.recognize(mp_image)

        # Draw landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Display gesture label
        if gesture_result.gestures:
            gesture = gesture_result.gestures[0][0].category_name
            score = gesture_result.gestures[0][0].score
            cv2.putText(frame, f"{gesture} ({score:.2f})", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

        # Show output
        cv2.imshow("GoogleAPI", frame)
        
        # Press ESC to quit
        if cv2.waitKey(1) & 0xFF == 27:
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()

