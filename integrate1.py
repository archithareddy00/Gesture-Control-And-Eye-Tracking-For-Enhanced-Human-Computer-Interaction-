import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np
from pykalman import KalmanFilter
from hmmlearn import hmm

# ---------------------------
# Initialization
# ---------------------------
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh

hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()

# Lock System
is_locked = True
control_mode = None
last_click_time = time.time()
blink_count = 0
last_blink_time = time.time()

# ---------------------------
# Kalman Filter for Cursor Smoothing
# ---------------------------
kf = KalmanFilter(
    initial_state_mean=np.array([0, 0, 0, 0]),
    transition_matrices=np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]),
    observation_matrices=np.array([[1, 0, 0, 0], [0, 1, 0, 0]]),
    initial_state_covariance=np.eye(4),
    transition_covariance=np.eye(4) * 0.1,
    observation_covariance=np.eye(2) * 1
)
state_means = np.array([0, 0, 0, 0])
state_covariances = np.eye(4)

# ---------------------------
# Hidden Markov Model (HMM) for Blink Detection
# ---------------------------
hmm_model = hmm.GaussianHMM(n_components=2, covariance_type="diag")
blink_patterns = np.array([[0], [1], [0], [1], [1], [0]])  # Simulated blink states
hmm_model.fit(blink_patterns)

# ---------------------------
# Function to Toggle Lock/Unlock
# ---------------------------
def toggle_lock():
    global is_locked
    is_locked = not is_locked
    print("LOCKED" if is_locked else "UNLOCKED")

# ---------------------------
# Function to Select Control Mode
# ---------------------------
def select_mode():
    global control_mode
    print("Choose Control Mode:")
    print("1 - Hand Gesture")
    print("2 - Eye Tracking")
    choice = input("Enter choice (1/2): ")
    if choice == "1":
        control_mode = "hand"
    elif choice == "2":
        control_mode = "eye"
    else:
        print("Invalid choice! Defaulting to Hand Gesture.")
        control_mode = "hand"

select_mode()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ---------------------------
    # Hand Gesture Mode
    # ---------------------------
    if control_mode == "hand":
        results = hands.process(rgb_frame)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                index_tip = hand_landmarks.landmark[8]
                middle_tip = hand_landmarks.landmark[12]
                ring_tip = hand_landmarks.landmark[16]
                thumb_tip = hand_landmarks.landmark[4]

                x, y = int(index_tip.x * frame.shape[1]), int(index_tip.y * frame.shape[0])

                # Display Hand Tracking
                cv2.circle(frame, (x, y), 10, (255, 0, 0), -1)

                # Move Cursor if Unlocked
                if not is_locked:
                    pyautogui.moveTo(x * screen_w // frame.shape[1], y * screen_h // frame.shape[0])

                # Lock/Unlock Gesture
                if abs(thumb_tip.x - index_tip.x) < 0.05 and abs(thumb_tip.y - index_tip.y) < 0.05:
                    toggle_lock()

                # Left Click Gesture
                if abs(index_tip.x - middle_tip.x) < 0.05 and abs(index_tip.y - middle_tip.y) < 0.05:
                    pyautogui.click()
                    print("Left Click")

                # Right Click Gesture
                if abs(index_tip.x - ring_tip.x) < 0.05 and abs(index_tip.y - ring_tip.y) < 0.05:
                    pyautogui.rightClick()
                    print("Right Click")

    # ---------------------------
    # Eye Tracking Mode with Kalman & HMM
    # ---------------------------
    elif control_mode == "eye":
        results = face_mesh.process(rgb_frame)
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                if len(face_landmarks.landmark) > 474:
                    left_eye = face_landmarks.landmark[474]
                    right_eye = face_landmarks.landmark[469]
                    left_eye_top = face_landmarks.landmark[159]
                    left_eye_bottom = face_landmarks.landmark[145]
                    right_eye_top = face_landmarks.landmark[386]
                    right_eye_bottom = face_landmarks.landmark[374]

                    eye_x = int(left_eye.x * screen_w)
                    eye_y = int(left_eye.y * screen_h)

                    # Kalman Filter Smoothing for Cursor Movement
                    observed_position = np.array([eye_x, eye_y])
                    state_means, state_covariances = kf.filter_update(state_means, state_covariances, observed_position)
                    smoothed_x, smoothed_y = int(state_means[0]), int(state_means[1])

                    if not is_locked:
                        pyautogui.moveTo(smoothed_x, smoothed_y, duration=0.1)

                    # Blink Detection
                    left_eye_ratio = abs(left_eye_top.y - left_eye_bottom.y)
                    right_eye_ratio = abs(right_eye_top.y - right_eye_bottom.y)

                    eye_threshold = 0.01
                    left_eye_closed = left_eye_ratio < eye_threshold
                    right_eye_closed = right_eye_ratio < eye_threshold

                    current_time = time.time()

                    # Use HMM to detect valid blink patterns
                    blink_state = np.array([[1 if left_eye_closed or right_eye_closed else 0]])
                    hmm_prediction = hmm_model.predict(blink_state)

                    # Left Click (Left Eye Blink)
                    if hmm_prediction == 1 and left_eye_closed and not right_eye_closed and (current_time - last_click_time > 1):
                        pyautogui.click()
                        print("Left Click (Left Eye Blinked)")
                        last_click_time = current_time

                    # Right Click (Right Eye Blink)
                    if hmm_prediction == 1 and right_eye_closed and not left_eye_closed and (current_time - last_click_time > 1):
                        pyautogui.rightClick()
                        print("Right Click (Right Eye Blinked)")
                        last_click_time = current_time

                    # Lock/Unlock (Blink Both Eyes Twice in 3 Seconds)
                    if left_eye_closed and right_eye_closed:
                        if current_time - last_blink_time < 3:
                            blink_count += 1
                        else:
                            blink_count = 1  

                        last_blink_time = current_time

                        if blink_count == 2:
                            toggle_lock()
                            blink_count = 0  

    cv2.putText(frame, f"Mode: {control_mode.upper()} | {'LOCKED' if is_locked else 'UNLOCKED'}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow("Gesture & Eye Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
