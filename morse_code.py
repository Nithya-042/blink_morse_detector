import cv2
import mediapipe as mp
import time
import numpy as np
from scipy.spatial import distance

# Morse dictionary
MORSE_CODE_DICT = {
    '.-': 'A', '-...': 'B', '-.-.': 'C', '-..': 'D', '.': 'E',
    '..-.': 'F', '--.': 'G', '....': 'H', '..': 'I', '.---': 'J',
    '-.-': 'K', '.-..': 'L', '--': 'M', '-.': 'N', '---': 'O',
    '.--.': 'P', '--.-': 'Q', '.-.': 'R', '...': 'S', '-': 'T',
    '..-': 'U', '...-': 'V', '.--': 'W', '-..-': 'X', '-.--': 'Y',
    '--..': 'Z', '-----': '0', '.----': '1', '..---': '2',
    '...--': '3', '....-': '4', '.....': '5', '-....': '6',
    '--...': '7', '---..': '8', '----.': '9'
}

# EAR calculation
def eye_aspect_ratio(eye_points, landmarks):
    p1 = np.array([landmarks[eye_points[0]].x, landmarks[eye_points[0]].y])
    p2 = np.array([landmarks[eye_points[1]].x, landmarks[eye_points[1]].y])
    p3 = np.array([landmarks[eye_points[2]].x, landmarks[eye_points[2]].y])
    p4 = np.array([landmarks[eye_points[3]].x, landmarks[eye_points[3]].y])
    p5 = np.array([landmarks[eye_points[4]].x, landmarks[eye_points[4]].y])
    p6 = np.array([landmarks[eye_points[5]].x, landmarks[eye_points[5]].y])

    A = distance.euclidean(p2, p6)
    B = distance.euclidean(p3, p5)
    C = distance.euclidean(p1, p4)
    return (A + B) / (2.0 * C)

# Eye landmark indices (mediapipe mesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

# Thresholds
EAR_THRESHOLD = 0.23
DOT_TIME = 0.25
DASH_TIME = 0.6
LETTER_PAUSE = 1.0
WORD_PAUSE = 2.0

cap = cv2.VideoCapture(0)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

blink_start = None
morse_sequence = ""
decoded_text = ""
last_blink_end = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # EAR for both eyes
            leftEAR = eye_aspect_ratio(LEFT_EYE, landmarks)
            rightEAR = eye_aspect_ratio(RIGHT_EYE, landmarks)
            ear = (leftEAR + rightEAR) / 2.0

            # Blink detection
            if ear < EAR_THRESHOLD:  # eyes closed
                if blink_start is None:
                    blink_start = time.time()
            else:  # eyes open
                if blink_start is not None:
                    blink_duration = time.time() - blink_start
                    blink_start = None
                    last_blink_end = time.time()

                    if blink_duration < DOT_TIME:
                        morse_sequence += "."
                    elif blink_duration < DASH_TIME:
                        morse_sequence += "-"
                    else:
                        morse_sequence += "-"

                    print("Morse so far:", morse_sequence)

            # Pause detection
            if blink_start is None:
                gap = time.time() - last_blink_end
                if morse_sequence and gap > LETTER_PAUSE:
                    decoded_text += MORSE_CODE_DICT.get(morse_sequence, '?')
                    morse_sequence = ""
                if gap > WORD_PAUSE:
                    decoded_text += " "

    # Show result
    cv2.putText(frame, f"Decoded: {decoded_text}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Mediapipe Morse Blink", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
