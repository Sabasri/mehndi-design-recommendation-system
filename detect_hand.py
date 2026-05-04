import cv2
import mediapipe as mp

# Load image
image = cv2.imread("hand.jpg")

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

# For drawing landmarks
mp_draw = mp.solutions.drawing_utils

# Process image
result = hands.process(rgb_image)

# If hand detected
if result.multi_hand_landmarks:
    for hand_landmarks in result.multi_hand_landmarks:
        mp_draw.draw_landmarks(
            image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )
        

# Show output
cv2.imshow("Hand and Finger Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
