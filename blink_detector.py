import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Blink detection threshold (Eye Aspect Ratio style)
def eye_aspect_ratio(landmarks, eye_indices):
    # Get the coordinates of eye landmarks
    pts = np.array([(landmarks[p].x, landmarks[p].y) for p in eye_indices])
    # Vertical distances
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    # Horizontal distance
    C = np.linalg.norm(pts[0] - pts[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Landmark indices for left and right eye (from Mediapipe face mesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]   # 6 points
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

cap = cv2.VideoCapture(0)

blink_count = 0
blink_state = False
EAR_THRESH = 0.25  # lower -> blink
with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            for landmarks in results.multi_face_landmarks:
                # Get EAR for both eyes
                ear_left = eye_aspect_ratio(landmarks.landmark, LEFT_EYE)
                ear_right = eye_aspect_ratio(landmarks.landmark, RIGHT_EYE)
                ear = (ear_left + ear_right) / 2.0

                if ear < EAR_THRESH and not blink_state:
                    blink_count += 1
                    blink_state = True
                elif ear >= EAR_THRESH:
                    blink_state = False

                cv2.putText(frame, f"Blinks: {blink_count}", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Draw face mesh
                mp_drawing.draw_landmarks(
                    frame, landmarks, mp_face_mesh.FACEMESH_CONTOURS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1),
                    mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1))

        cv2.imshow("Blink Detector (Mediapipe)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
