import json, os, sys, numpy as np, cv2
root = os.path.join(sys.argv[1], "pick cube", "episode_0002"); os.makedirs(os.path.join(root, "colors"), exist_ok=True)
labels = {"color_0": ("HEAD LEFT", (90, 200, 255)), "color_1": ("HEAD RIGHT", (90, 255, 160)), "color_2": ("LEFT WRIST", (255, 180, 90)), "color_3": ("RIGHT WRIST", (200, 120, 255))}
for i in range(60):
    for k, (t, c) in labels.items():
        img = np.full((448, 544, 3) if k in ("color_0", "color_1") else (480, 640, 3), 35, np.uint8)
        cv2.putText(img, f"{t} {i}", (40, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.4, c, 3); cv2.imwrite(os.path.join(root, "colors", f"{i:06d}_{k}.jpg"), img)
info = {"version": "1.0.0", "date": "2026-11-28", "image": {"width": 640, "height": 480, "fps": 30.0}}
with open(os.path.join(root, "data.json"), "w") as f:
    f.write("{\n\"info\": " + json.dumps(info) + ",\n\"text\": " + json.dumps({"goal": "pick up cube.", "desc": "synthetic 4-camera test", "steps": ""}) + ",\n\"data\": [\n")
    f.write(",\n".join(json.dumps({"idx": i, "colors": {k: f"colors/{i:06d}_{k}.jpg" for k in labels}, "states": {"left_arm": {"qpos": [0.1 * i / 60] * 7}}, "actions": {"left_arm": {"qpos": [0.1] * 7}}}) for i in range(60)) + "\n]\n}")
print("wrote", root)
