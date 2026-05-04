import cv2
import mediapipe as mp
import math

# Load image
image = cv2.imread("hand.jpg")
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

# Process image
results = hands.process(rgb)

# Distance function
def distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

if results.multi_hand_landmarks:
    hand = results.multi_hand_landmarks[0]
    lm = hand.landmark

    # Palm width
    palm_width = distance(lm[5], lm[17])

    # Finger lengths
    index_len = distance(lm[5], lm[8])
    middle_len = distance(lm[9], lm[12])
    ring_len = distance(lm[13], lm[16])
    little_len = distance(lm[17], lm[20])

    print("Palm Width :", palm_width)
    print("Index Finger Length :", index_len)
    print("Middle Finger Length:", middle_len)
    print("Ring Finger Length  :", ring_len)
    print("Little Finger Length:", little_len)

    hand_features = [
        palm_width,
        index_len,
        middle_len,
        ring_len,
        little_len
    ]

    print("\nFinal Hand Feature Vector:")
    print(hand_features)

else:
    print("No hand detected")

import csv

with open("hand_features.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Palm", "Index", "Middle", "Ring", "Little"])
    writer.writerow(hand_features)
