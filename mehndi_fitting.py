import cv2
import mediapipe as mp
import numpy as np
import os

# =============================================================
# CONFIGURATION
# =============================================================
HAND_IMAGE = "hand.jpg"
RECOMMENDED_PATH_FILE = "recommended_image_paths.txt"

# CRITICAL: Use ORIGINAL dataset images, NOT extracted ones
# The extracted color images have black backgrounds 
# that ruin blending
DESIGN_DIR_PRIMARY = "dataset"
DESIGN_DIR_FALLBACK = "extracted_designs/color"

OUTPUT_DIR = "output_results"
FINAL_OUTPUT = "final_mehndi_output.jpg"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Overlay parameters
DESIGN_OPACITY = 0.75          # How visible the mehndi is
BLEND_MODE = "overlay"         # "overlay", "softlight", or "normal"
DEBUG = True                   # Save debug images


# =============================================================
# STEP 1: FIND BEST DESIGN IMAGE SOURCE
# =============================================================
def resolve_design_path(recommended_path):
    """
    Try to find the original dataset image instead of 
    the extracted version (which has black background).
    """
    filename = os.path.basename(recommended_path)

    # Parse: "arabic_img001.jpg" -> category="arabic", file="img001.jpg"
    parts = filename.split("_", 1)
    if len(parts) == 2:
        category, original_name = parts[0], parts[1]
        original_path = os.path.join(DESIGN_DIR_PRIMARY, category, original_name)

        if os.path.exists(original_path):
            print(f"    Using original: {original_path}")
            return original_path

    # Fallback to the recommended path itself
    if os.path.exists(recommended_path):
        print(f"    Using extracted: {recommended_path}")
        return recommended_path

    raise FileNotFoundError(f"Design not found: {recommended_path}")


# =============================================================
# STEP 2: HAND DETECTION
# =============================================================
class HandInfo:
    """All hand geometry needed for fitting."""

    def __init__(self, landmarks, w, h):
        self.w = w
        self.h = h
        self.lm = landmarks

        # All 21 points in pixel coords
        self.pts = np.array([
            [lm.x * w, lm.y * h] for lm in landmarks
        ], dtype=np.float32)

    @property
    def wrist(self):
        return self.pts[0]

    @property
    def center(self):
        return self.pts[[0, 5, 9, 13, 17]].mean(axis=0)

    @property
    def angle_deg(self):
        d = self.pts[9] - self.pts[0]
        return np.degrees(np.arctan2(d[0], -d[1]))

    @property
    def palm_width(self):
        return np.linalg.norm(self.pts[5] - self.pts[17])

    @property
    def palm_height(self):
        return np.linalg.norm(self.pts[0] - self.pts[9])

    @property
    def hand_length(self):
        """Full length: wrist to middle fingertip."""
        return np.linalg.norm(self.pts[0] - self.pts[12])

    def bounding_box(self, padding=30):
        """Bounding box around all landmarks."""
        xs = self.pts[:, 0]
        ys = self.pts[:, 1]

        x1 = max(0, int(xs.min()) - padding)
        y1 = max(0, int(ys.min()) - padding)
        x2 = min(self.w, int(xs.max()) + padding)
        y2 = min(self.h, int(ys.max()) + padding)

        return x1, y1, x2, y2

    def get_hand_contour(self):
        """
        Ordered contour points tracing the hand outline.
        Goes: wrist → thumb → index → middle → ring → pinky → wrist
        """
        # Fingertip order for contour
        contour_ids = [
            0, 1, 2, 3, 4,       # wrist → thumb tip
            3, 2, 5, 6, 7, 8,    # back to index
            7, 6, 9, 10, 11, 12, # back to middle
            11, 10, 13, 14, 15, 16,  # ring
            15, 14, 17, 18, 19, 20,  # pinky
            17, 0                     # back to wrist
        ]
        return self.pts[contour_ids].astype(np.int32)

    def get_mask(self, shape, use_convex=True):
        """Hand region mask."""
        mask = np.zeros(shape[:2], dtype=np.uint8)

        if use_convex:
            hull = cv2.convexHull(self.pts.astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 255)
        else:
            contour = self.get_hand_contour()
            cv2.fillPoly(mask, [contour], 255)

        # Smooth edges
        mask = cv2.GaussianBlur(mask, (15, 15), 0)
        return mask

    def get_perspective_dst(self):
        """
        4 destination points on the hand for perspective mapping.
        Covers full hand from fingertips to wrist.
        """
        # Top-left: index fingertip area
        tl = self.pts[8]
        # Top-right: pinky fingertip area
        tr = self.pts[20]
        # Bottom-right: pinky base / wrist side
        br = (self.pts[17] + self.pts[0]) / 2
        # Bottom-left: thumb base / wrist side
        bl = (self.pts[1] + self.pts[0]) / 2

        # Expand slightly
        center = (tl + tr + br + bl) / 4
        quad = np.array([tl, tr, br, bl], dtype=np.float32)
        quad = center + (quad - center) * 1.15

        return quad


def detect_hand(image_path):
    """Detect hand in image, return image and HandInfo."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    mp_hands = mp.solutions.hands
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

    if not results.multi_hand_landmarks:
        raise ValueError("No hand detected!")

    lm = results.multi_hand_landmarks[0].landmark
    h, w = img.shape[:2]
    info = HandInfo(lm, w, h)

    print(f"    Hand detected: center=({info.center[0]:.0f},{info.center[1]:.0f}), "
          f"angle={info.angle_deg:.1f}°, palm={info.palm_width:.0f}x{info.palm_height:.0f}")

    return img, info


# =============================================================
# STEP 3: EXTRACT MEHNDI PATTERN FROM DESIGN IMAGE
# =============================================================
def extract_mehndi_pattern(design_path):
    """
    Extract the mehndi pattern from a design image.
    Works with ORIGINAL dataset images (mehndi on skin).
    
    Returns:
        pattern_gray: grayscale pattern (white = mehndi lines)
        confidence: how well the extraction worked (0-1)
    """
    img = cv2.imread(design_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {design_path}")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ---- Method 1: Adaptive threshold (works for most) ----
    blur = cv2.GaussianBlur(gray, (11, 11), 0)
    adapt = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=10
    )

    # ---- Method 2: Dark region detection (henna is dark) ----
    # Detect dark brown/black regions
    lower_dark = np.array([0, 30, 20])
    upper_dark = np.array([25, 255, 160])
    dark_mask = cv2.inRange(hsv, lower_dark, upper_dark)

    # Also very dark pixels
    _, very_dark = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

    # ---- Method 3: Edge-based detection ----
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    # ---- Combine all methods ----
    combined = cv2.bitwise_or(adapt, dark_mask)
    combined = cv2.bitwise_or(combined, edges)

    # ---- Detect skin to limit pattern to hand area ----
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, np.array([0, 125, 70]), np.array([255, 180, 135]))

    # Expand skin mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=3)
    skin = cv2.dilate(skin, kernel, iterations=2)

    # Constrain pattern to skin region  
    combined = cv2.bitwise_and(combined, skin)

    # ---- Clean up ----
    kernel_small = np.ones((3, 3), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_small, iterations=2)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_small, iterations=1)

    # Remove very small components (noise)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    min_area = (w * h) * 0.0005  # 0.05% of image
    cleaned = np.zeros_like(combined)
    for cnt in contours:
        if cv2.contourArea(cnt) > min_area:
            cv2.drawContours(cleaned, [cnt], -1, 255, -1)

    # Smooth
    pattern = cv2.GaussianBlur(cleaned, (5, 5), 0)

    # Confidence = percentage of hand area covered by pattern
    skin_area = np.sum(skin > 0)
    pattern_area = np.sum(pattern > 0)
    confidence = pattern_area / max(skin_area, 1)

    print(f"    Pattern extraction: {pattern_area} pixels, "
          f"confidence={confidence:.2f}")

    return pattern, confidence


# =============================================================
# STEP 4: DIRECT DESIGN WARPING (ALTERNATIVE APPROACH)
# =============================================================
def prepare_design_for_overlay(design_path):
    """
    Prepare the full design image for warping.
    Creates a clean version with transparent background.
    """
    img = cv2.imread(design_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {design_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ---- Find the hand/design region (not background) ----
    # Detect non-uniform background
    blur = cv2.GaussianBlur(gray, (51, 51), 0)
    diff = cv2.absdiff(gray, blur)
    _, foreground = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)

    # Also use saturation (skin/henna has saturation, plain bg doesn't)
    sat = hsv[:, :, 1]
    _, sat_mask = cv2.threshold(sat, 25, 255, cv2.THRESH_BINARY)

    # Combine
    fg_mask = cv2.bitwise_or(foreground, sat_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=5)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # Find largest contour (the hand)
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        fg_mask = np.zeros_like(fg_mask)
        cv2.drawContours(fg_mask, [largest], -1, 255, -1)

    fg_mask = cv2.GaussianBlur(fg_mask, (11, 11), 0)

    return img, fg_mask


# =============================================================
# STEP 5: WARP DESIGN ONTO HAND
# =============================================================
def warp_design_to_hand(design_img, design_mask, hand_info, target_shape):
    """
    Perspective warp the entire design image onto the hand region.
    """
    dh, dw = design_img.shape[:2]
    th, tw = target_shape[:2]

    # Source: design image corners
    src = np.array([
        [0, 0],
        [dw - 1, 0],
        [dw - 1, dh - 1],
        [0, dh - 1]
    ], dtype=np.float32)

    # Destination: hand quadrilateral
    dst = hand_info.get_perspective_dst()

    # Clamp to image bounds
    dst[:, 0] = np.clip(dst[:, 0], 0, tw - 1)
    dst[:, 1] = np.clip(dst[:, 1], 0, th - 1)

    M = cv2.getPerspectiveTransform(src, dst)

    warped_img = cv2.warpPerspective(
        design_img, M, (tw, th),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    warped_mask = cv2.warpPerspective(
        design_mask, M, (tw, th),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return warped_img, warped_mask


# =============================================================
# STEP 6: EXTRACT MEHNDI LINES FROM WARPED DESIGN
# =============================================================
def extract_lines_from_warped(warped_img, warped_mask, hand_img):
    """
    After warping the design onto the hand coordinates,
    extract just the mehndi LINE PATTERNS (not skin).
    
    This is the KEY step that was missing before.
    """
    gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)

    # Only look within the warped region
    roi_mask = (warped_mask > 30).astype(np.uint8) * 255

    # ---- Adaptive threshold to find dark lines ----
    blur = cv2.GaussianBlur(gray, (15, 15), 0)

    adapt = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=25,
        C=8
    )

    # Constrain to warped region
    lines = cv2.bitwise_and(adapt, roi_mask)

    # ---- Also get dark pixels directly ----
    _, dark = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)
    dark = cv2.bitwise_and(dark, roi_mask)

    # Combine
    pattern = cv2.bitwise_or(lines, dark)

    # ---- Remove noise ----
    kernel = np.ones((3, 3), np.uint8)
    pattern = cv2.morphologyEx(pattern, cv2.MORPH_CLOSE, kernel, iterations=1)
    pattern = cv2.morphologyEx(pattern, cv2.MORPH_OPEN, kernel, iterations=1)

    # Remove tiny components
    contours, _ = cv2.findContours(pattern, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    cleaned = np.zeros_like(pattern)
    for cnt in contours:
        if cv2.contourArea(cnt) > 50:
            cv2.drawContours(cleaned, [cnt], -1, 255, -1)

    # Smooth edges
    cleaned = cv2.GaussianBlur(cleaned, (3, 3), 0)

    return cleaned


# =============================================================
# STEP 7: BLEND MEHNDI ONTO HAND (REALISTIC)
# =============================================================
def blend_mehndi_realistic(hand_img, pattern_mask, hand_mask,
                            henna_color=(25, 40, 90)):
    """
    Apply mehndi pattern onto hand with realistic henna appearance.
    
    Uses OVERLAY blend mode — this is what makes it look natural.
    The pattern darkens the skin in a brown tone, preserving
    skin texture underneath.
    """
    h, w = hand_img.shape[:2]
    result = hand_img.copy().astype(np.float64)
    hand_f = hand_img.astype(np.float64)

    # ---- Constrain to hand region only ----
    pattern_f = pattern_mask.astype(np.float64) / 255.0
    hand_f_mask = hand_mask.astype(np.float64) / 255.0

    alpha = pattern_f * hand_f_mask

    # Feather edges
    alpha = cv2.GaussianBlur(alpha, (7, 7), 0)
    alpha *= DESIGN_OPACITY

    alpha3 = np.stack([alpha] * 3, axis=-1)

    # ---- Create henna-colored design layer ----
    henna_layer = np.full_like(hand_f, henna_color, dtype=np.float64)

    if BLEND_MODE == "overlay":
        # ---- OVERLAY BLEND ----
        # Formula: 
        #   if base < 0.5: 2 * base * overlay
        #   else: 1 - 2*(1-base)*(1-overlay)
        # This naturally darkens light areas and 
        # lightens dark areas — perfect for henna on skin

        base = hand_f / 255.0
        overlay = henna_layer / 255.0

        low = 2.0 * base * overlay
        high = 1.0 - 2.0 * (1.0 - base) * (1.0 - overlay)

        mask_low = (base < 0.5).astype(np.float64)
        blended = low * mask_low + high * (1.0 - mask_low)
        blended *= 255.0

        result = hand_f * (1.0 - alpha3) + blended * alpha3

    elif BLEND_MODE == "softlight":
        # ---- SOFT LIGHT BLEND ----
        base = hand_f / 255.0
        overlay = henna_layer / 255.0

        blended = (1.0 - 2.0 * overlay) * base * base + 2.0 * overlay * base
        blended *= 255.0

        result = hand_f * (1.0 - alpha3) + blended * alpha3

    else:
        # ---- NORMAL BLEND ----
        result = hand_f * (1.0 - alpha3) + henna_layer * alpha3

    # ---- Preserve skin texture ----
    gray = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    texture = gray - cv2.GaussianBlur(gray, (21, 21), 0)
    texture_3ch = np.stack([texture * alpha * 0.4] * 3, axis=-1)
    result += texture_3ch

    result = np.clip(result, 0, 255).astype(np.uint8)

    # ---- Sharpen mehndi lines slightly ----
    sharp_kernel = np.array([
        [0, -0.5, 0],
        [-0.5, 3, -0.5],
        [0, -0.5, 0]
    ])

    sharpened = cv2.filter2D(result, -1, sharp_kernel)

    # Only sharpen in mehndi areas
    sharp_mask = (alpha > 0.1).astype(np.float64)
    sharp_3ch = np.stack([sharp_mask] * 3, axis=-1)

    result = (result.astype(np.float64) * (1 - sharp_3ch * 0.3) +
              sharpened.astype(np.float64) * sharp_3ch * 0.3)

    result = np.clip(result, 0, 255).astype(np.uint8)

    return result


# =============================================================
# STEP 8: COMPLETE PIPELINE
# =============================================================
def fit_mehndi_on_hand(hand_path, design_path):
    """
    Complete pipeline:
      1. Detect hand in user photo
      2. Load design image
      3. Warp design to match hand position/angle/size
      4. Extract mehndi line patterns from warped design
      5. Blend with realistic henna appearance
    """
    print(f"\n{'='*60}")
    print(f"  MEHNDI FITTING PIPELINE")
    print(f"{'='*60}")

    # ---- 1. Detect hand ----
    print("\n  [1/5] Detecting hand...")
    hand_img, hand_info = detect_hand(hand_path)

    # ---- 2. Load design ----
    print("  [2/5] Loading design...")
    design_img, design_fg_mask = prepare_design_for_overlay(design_path)
    print(f"    Design: {design_img.shape[1]}x{design_img.shape[0]}")

    # ---- 3. Warp design onto hand ----
    print("  [3/5] Warping design to hand...")
    warped_img, warped_mask = warp_design_to_hand(
        design_img, design_fg_mask, hand_info, hand_img.shape
    )

    # ---- 4. Extract pattern lines ----
    print("  [4/5] Extracting mehndi lines...")
    pattern = extract_lines_from_warped(warped_img, warped_mask, hand_img)

    pattern_pixels = np.sum(pattern > 0)
    print(f"    Pattern pixels: {pattern_pixels}")

    if pattern_pixels < 500:
        print("    ⚠ Very few pattern pixels detected!")
        print("    Trying alternative extraction...")
        pattern = alternative_extraction(warped_img, warped_mask)

    # ---- 5. Hand mask for constraining ----
    hand_mask = hand_info.get_mask(hand_img.shape, use_convex=True)

    # ---- 6. Blend ----
    print("  [5/5] Blending with henna effect...")
    result = blend_mehndi_realistic(hand_img, pattern, hand_mask)

    # ---- Debug outputs ----
    if DEBUG:
        debug_dir = os.path.join(OUTPUT_DIR, "debug")
        os.makedirs(debug_dir, exist_ok=True)

        # Landmarks visualization
        lm_img = hand_img.copy()
        for i, pt in enumerate(hand_info.pts):
            cv2.circle(lm_img, (int(pt[0]), int(pt[1])),
                       4, (0, 255, 0), -1)
        quad = hand_info.get_perspective_dst().astype(np.int32)
        cv2.polylines(lm_img, [quad], True, (0, 0, 255), 2)

        cv2.imwrite(os.path.join(debug_dir, "1_landmarks.jpg"), lm_img)
        cv2.imwrite(os.path.join(debug_dir, "2_warped_design.jpg"), warped_img)
        cv2.imwrite(os.path.join(debug_dir, "3_warped_mask.jpg"), warped_mask)
        cv2.imwrite(os.path.join(debug_dir, "4_pattern.jpg"), pattern)
        cv2.imwrite(os.path.join(debug_dir, "5_hand_mask.jpg"), hand_mask)
        cv2.imwrite(os.path.join(debug_dir, "6_result.jpg"), result)
        print(f"    Debug saved to: {debug_dir}/")

    return result


def alternative_extraction(warped_img, warped_mask):
    """
    Fallback extraction when primary method finds too few pixels.
    Uses stronger thresholding.
    """
    gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
    roi = (warped_mask > 20).astype(np.uint8) * 255

    # CLAHE for better contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Strong adaptive threshold
    adapt = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15,
        C=5
    )

    result = cv2.bitwise_and(adapt, roi)

    kernel = np.ones((2, 2), np.uint8)
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)

    return result


# =============================================================
# STEP 9: PROCESS ALL DESIGNS
# =============================================================
def main():
    print("=" * 60)
    print("  MEHNDI VIRTUAL TRY-ON SYSTEM")
    print("=" * 60)

    # ---- Load recommended paths ----
    if not os.path.exists(RECOMMENDED_PATH_FILE):
        raise FileNotFoundError(
            f"{RECOMMENDED_PATH_FILE} not found. "
            f"Run the recommendation system first."
        )

    with open(RECOMMENDED_PATH_FILE, "r") as f:
        raw_paths = [l.strip() for l in f if l.strip()]

    print(f"\nFound {len(raw_paths)} recommended design(s)")

    # ---- Process each design ----
    results = []

    for i, raw_path in enumerate(raw_paths):
        try:
            print(f"\n--- Design {i+1}/{len(raw_paths)} ---")

            # Try to find original dataset image
            design_path = resolve_design_path(raw_path)

            # Fit mehndi
            output = fit_mehndi_on_hand(HAND_IMAGE, design_path)

            # Save
            out_name = f"result_{i+1}.jpg"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            cv2.imwrite(out_path, output)
            print(f"  ✔ Saved: {out_path}")

            results.append((output, out_path))

        except Exception as e:
            print(f"  ✘ Failed: {e}")
            import traceback
            traceback.print_exc()
            continue

    if not results:
        print("\n✘ No results generated!")
        return

    # ---- Save best result ----
    best, best_path = results[0]
    cv2.imwrite(FINAL_OUTPUT, best)
    print(f"\n✔ Best result: {FINAL_OUTPUT}")

    # ---- Create comparison grid ----
    hand_img = cv2.imread(HAND_IMAGE)
    target_h = 500
    scale = target_h / hand_img.shape[0]
    target_w = int(hand_img.shape[1] * scale)

    images = [cv2.resize(hand_img, (target_w, target_h))]
    cv2.putText(images[0], "Original", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    for i, (img, _) in enumerate(results):
        r = cv2.resize(img, (target_w, target_h))
        cv2.putText(r, f"Design #{i+1}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        images.append(r)

    cols = min(4, len(images))
    rows_list = []
    for r in range(0, len(images), cols):
        row = images[r:r+cols]
        while len(row) < cols:
            row.append(np.zeros_like(row[0]))
        rows_list.append(np.hstack(row))

    grid = np.vstack(rows_list)
    grid_path = os.path.join(OUTPUT_DIR, "comparison.jpg")
    cv2.imwrite(grid_path, grid)
    print(f"✔ Comparison: {grid_path}")

    # ---- Display ----
    display = cv2.resize(grid, None, fx=0.6, fy=0.6)
    cv2.imshow("Mehndi Try-On Results", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print(f"\n{'='*60}")
    print(f"  DONE — {len(results)} designs fitted successfully")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()