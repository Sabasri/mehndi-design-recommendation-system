# Example hand features (use your output values)
palm = 0.149771444561731
index_f = 0.2640062118854069
middle_f = 0.2976150137768597
ring_f = 0.286835256021569
little_f = 0.231518607548779

# Normalize
norm_features = [
    index_f / palm,
    middle_f / palm,
    ring_f / palm,
    little_f / palm
]

print("Normalized Hand Features:")
print(norm_features)

import csv

with open("normalized_hand_features.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Index", "Middle", "Ring", "Little"])
    writer.writerow(norm_features)
