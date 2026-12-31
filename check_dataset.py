
import os

folders = [
    "plastic_bottle",
    "cardboard",
    "metal_can",
    "glass_bottle",
    "multilayer_packaging"
]

for folder in folders:
    path = os.path.join("dataset", folder)
    count = 0

    for root, dirs, files in os.walk(path):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                count += 1

    print(folder, ":", count, "images")
