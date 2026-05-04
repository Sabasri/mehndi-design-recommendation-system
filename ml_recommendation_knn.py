import os
import cv2
import numpy as np
import joblib
import tensorflow as tf
from sklearn.neighbors import NearestNeighbors
from collections import OrderedDict

# =============================
# CONFIGURATION
# =============================
DESIGN_DIR = "extracted_designs/color"
MODEL_DIR = "models"
MIN_RECOMMENDATIONS = 3      # Minimum recommendations to guarantee
MAX_RECOMMENDATIONS = 6      # Maximum recommendations to return
KNN_CANDIDATES = 20          # Fetch more candidates for filtering

STYLE_MAP = {
    "arabic": 0,
    "floral": 1,
    "mandala": 2,
    "minimal": 3
}

REVERSE_STYLE_MAP = {v: k for k, v in STYLE_MAP.items()}

os.makedirs(MODEL_DIR, exist_ok=True)

# =============================
# LOAD CNN MODEL
# =============================
cnn_model = tf.keras.applications.MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)


# =============================
# CNN FEATURE EXTRACTION
# =============================
def extract_cnn_feature(image_path):
    """Extract a 1280-d feature vector using MobileNetV2."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found or unreadable: {image_path}")

    img = cv2.resize(img, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img.astype(np.float32))
    img = np.expand_dims(img, axis=0)

    feature = cnn_model.predict(img, verbose=0)
    return feature.flatten()


# =============================
# BUILD FEATURE DATABASE
# =============================
def build_feature_database():
    """Scan all extracted designs, compute CNN features, and persist them."""
    features, styles, names = [], [], []
    skipped = 0

    files = sorted(os.listdir(DESIGN_DIR))
    total = len([f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))])

    print(f"\nBuilding feature database from {total} images...")

    for i, file in enumerate(files):
        if not file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        # ---- Style label from filename prefix ----
        style_name = file.split("_")[0].lower()
        if style_name not in STYLE_MAP:
            print(f"  ⚠ Skipping (unknown style prefix): {file}")
            skipped += 1
            continue

        path = os.path.join(DESIGN_DIR, file)

        try:
            feature = extract_cnn_feature(path)
        except Exception as e:
            print(f"  ✘ Error processing {file}: {e}")
            skipped += 1
            continue

        features.append(feature)
        styles.append(STYLE_MAP[style_name])
        names.append(file)

        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"  Processed {i + 1}/{total}")

    features = np.array(features)
    styles = np.array(styles)
    names = np.array(names)

    # ---- Persist ----
    np.save(os.path.join(MODEL_DIR, "cnn_features.npy"), features)
    np.save(os.path.join(MODEL_DIR, "styles.npy"), styles)
    np.save(os.path.join(MODEL_DIR, "names.npy"), names)

    print(f"\n✔ Feature database built: {len(features)} designs indexed, {skipped} skipped")
    print(f"  Style distribution:")
    for style_name, style_id in STYLE_MAP.items():
        count = np.sum(styles == style_id)
        print(f"    {style_name}: {count}")

    return features, styles, names


# =============================
# TRAIN KNN MODEL
# =============================
def train_knn(features):
    """
    Train a KNN model with enough neighbors to allow
    post-filtering while still guaranteeing MIN_RECOMMENDATIONS.
    """
    # n_neighbors can't exceed the dataset size
    k = min(KNN_CANDIDATES, len(features))

    knn = NearestNeighbors(
        n_neighbors=k,
        metric="cosine",
        algorithm="brute"
    )
    knn.fit(features)

    joblib.dump(knn, os.path.join(MODEL_DIR, "cnn_knn_model.pkl"))
    print(f"✔ KNN model trained (k={k})")

    return knn


# =============================
# DIVERSITY FILTER
# =============================
def diversify_results(features_db, indices, distances, threshold=0.15):
    """
    Remove near-duplicate recommendations.
    If two candidates have cosine distance < threshold between each other,
    keep only the one closer to the query.
    """
    selected = []
    selected_features = []

    for idx, dist in zip(indices, distances):
        candidate_feat = features_db[idx]

        is_duplicate = False
        for sel_feat in selected_features:
            # Cosine similarity between two candidates
            sim = np.dot(candidate_feat, sel_feat) / (
                np.linalg.norm(candidate_feat) * np.linalg.norm(sel_feat) + 1e-8
            )
            if sim > (1.0 - threshold):  # Too similar to an already-selected result
                is_duplicate = True
                break

        if not is_duplicate:
            selected.append((idx, dist))
            selected_features.append(candidate_feat)

    return selected


# =============================
# RECOMMENDATION FUNCTION
# =============================
def recommend_mehndi(query_image, preferred_style=None):
    """
    Recommend mehndi designs for a query image.

    Strategy:
      1. Fetch KNN_CANDIDATES nearest neighbors
      2. Filter by preferred style (if given)
      3. Apply diversity filter to remove near-duplicates
      4. If style-filtered results < MIN_RECOMMENDATIONS,
         backfill with top cross-style matches (clearly labeled)
      5. Return at least MIN_RECOMMENDATIONS, up to MAX_RECOMMENDATIONS
    """
    # ---- Load persisted artifacts ----
    knn = joblib.load(os.path.join(MODEL_DIR, "cnn_knn_model.pkl"))
    features_db = np.load(os.path.join(MODEL_DIR, "cnn_features.npy"))
    styles = np.load(os.path.join(MODEL_DIR, "styles.npy"))
    names = np.load(os.path.join(MODEL_DIR, "names.npy"), allow_pickle=True)

    # ---- Extract query feature ----
    query_feature = extract_cnn_feature(query_image).reshape(1, -1)

    # ---- KNN search ----
    distances, indices = knn.kneighbors(query_feature)
    distances = distances[0]
    indices = indices[0]

    # ---- Diversify ----
    diverse_candidates = diversify_results(features_db, indices, distances)

    # ---- Separate into style-matched and fallback ----
    style_matched = []
    fallback = []

    for idx, dist in diverse_candidates:
        similarity = round((1.0 - dist) * 100, 1)   # cosine distance → % similarity
        design_style = REVERSE_STYLE_MAP.get(styles[idx], "unknown")

        entry = {
            "filename": names[idx],
            "style": design_style,
            "similarity": similarity,
            "is_style_match": True
        }

        if preferred_style and styles[idx] == STYLE_MAP.get(preferred_style, -1):
            style_matched.append(entry)
        elif preferred_style is None:
            style_matched.append(entry)
        else:
            entry["is_style_match"] = False
            fallback.append(entry)

    # ---- Guarantee minimum recommendations ----
    recommendations = style_matched[:MAX_RECOMMENDATIONS]

    if len(recommendations) < MIN_RECOMMENDATIONS:
        needed = MIN_RECOMMENDATIONS - len(recommendations)
        recommendations.extend(fallback[:needed])
        if needed > 0:
            print(f"\n⚠ Only {len(style_matched)} '{preferred_style}' matches found. "
                  f"Added {min(needed, len(fallback))} cross-style suggestions.")

    # ---- Final sort by similarity ----
    recommendations.sort(key=lambda x: x["similarity"], reverse=True)

    return recommendations


# =============================
# DISPLAY RESULTS
# =============================
def display_recommendations(recommendations):
    """Pretty-print the recommendation list."""
    print("\n" + "=" * 55)
    print("       MEHNDI DESIGN RECOMMENDATIONS")
    print("=" * 55)

    if not recommendations:
        print("  ✘ No recommendations found. Add more designs to dataset.")
        return

    for i, rec in enumerate(recommendations, 1):
        match_tag = "✔ STYLE MATCH" if rec["is_style_match"] else "↪ SUGGESTION"
        print(f"\n  #{i}  {rec['filename']}")
        print(f"      Style     : {rec['style'].capitalize()}")
        print(f"      Similarity: {rec['similarity']}%")
        print(f"      Status    : {match_tag}")

    print("\n" + "=" * 55)


# =============================
# SAVE TOP RESULTS
# =============================
def save_results(recommendations):
    """Persist recommended paths for downstream use (e.g., AR overlay)."""
    output_file = "recommended_image_paths.txt"
    paths = []

    for rec in recommendations:
        path = os.path.join(DESIGN_DIR, rec["filename"])
        paths.append(path)

    with open(output_file, "w") as f:
        for p in paths:
            f.write(p + "\n")

    print(f"\n✔ {len(paths)} recommended paths saved to: {output_file}")
    print(f"  Best match: {paths[0]}")

    return paths


# =============================
# MAIN EXECUTION
# =============================
if __name__ == "__main__":

    # ---- Step 1: Build database & train ----
    features, styles, names = build_feature_database()
    knn = train_knn(features)

    # ---- Step 2: Query ----
    USER_IMAGE = "hand.jpg"
    STYLE_PREFERENCE = "mandala"      # Set to None for style-agnostic search

    print(f"\nQuerying with: {USER_IMAGE}")
    print(f"Style preference: {STYLE_PREFERENCE or 'Any'}")

    results = recommend_mehndi(
        query_image=USER_IMAGE,
        preferred_style=STYLE_PREFERENCE
    )

    # ---- Step 3: Display & save ----
    display_recommendations(results)
    saved_paths = save_results(results)