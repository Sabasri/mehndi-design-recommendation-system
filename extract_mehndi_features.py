import cv2
import numpy as np
import os

# -----------------------------
# CONFIG
# -----------------------------
DATASET_DIR = "dataset"
MASK_OUT_DIR = "extracted_designs/masks"
COLOR_OUT_DIR = "extracted_designs/color"

os.makedirs(MASK_OUT_DIR, exist_ok=True)
os.makedirs(COLOR_OUT_DIR, exist_ok=True)

TARGET_SIZE = (600, 800)  # width, height

# -----------------------------
# PROCESS DATASET
# -----------------------------
for category in os.listdir(DATASET_DIR):
    category_path = os.path.join(DATASET_DIR, category)

    if not os.path.isdir(category_path):
        continue

    print(f"\nProcessing category: {category}")

    for file in os.listdir(category_path):
        if not file.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        image_path = os.path.join(category_path, file)
        image = cv2.imread(image_path)

        if image is None:
            print("Failed to load:", image_path)
            continue

        # -----------------------------
        # 1. Resize
        # -----------------------------
        image = cv2.resize(image, TARGET_SIZE)
        original = image.copy()

        # -----------------------------
        # 2. Convert to HSV
        # -----------------------------
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # -----------------------------
        # 3. Henna Color Range (Brown)
        # -----------------------------
        lower_henna = np.array([5, 60, 20])
        upper_henna = np.array([25, 255, 200])

        henna_mask = cv2.inRange(hsv, lower_henna, upper_henna)

        # -----------------------------
        # 4. Morphological Cleaning
        # -----------------------------
        kernel = np.ones((3, 3), np.uint8)
        henna_mask = cv2.morphologyEx(henna_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        henna_mask = cv2.morphologyEx(henna_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # -----------------------------
        # 5. Edge Preservation
        # -----------------------------
        edges = cv2.Canny(henna_mask, 80, 160)
        henna_mask = cv2.bitwise_or(henna_mask, edges)

        henna_mask = cv2.GaussianBlur(henna_mask, (5, 5), 0)

        _, binary_mask = cv2.threshold(henna_mask, 50, 255, cv2.THRESH_BINARY)

        # -----------------------------
        # 6. Extract Color Mehndi
        # -----------------------------
        extracted_color = cv2.bitwise_and(original, original, mask=binary_mask)

        # -----------------------------
        # 7. Save Outputs
        # -----------------------------
        base_name = f"{category}_{file}"

        cv2.imwrite(
            os.path.join(MASK_OUT_DIR, base_name),
            binary_mask
        )

        cv2.imwrite(
            os.path.join(COLOR_OUT_DIR, base_name),
            extracted_color
        )

        print("✔ Extracted:", base_name)

print("\n Mehndi extraction completed successfully.")