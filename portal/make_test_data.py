"""Writes one synthetic episode in EpisodeWriter's layout, to exercise the portal's data browser."""
import json, os, sys, numpy as np, cv2
root = os.path.join(sys.argv[1], "pick cube", "episode_0001"); os.makedirs(os.path.join(root, "colors"), exist_ok=True)
for d in ("depths", "audios"): os.makedirs(os.path.join(root, d), exist_ok=True)
for i in range(90):
    img = np.full((448, 544, 3), 40, np.uint8); cv2.putText(img, f"test frame {i}", (60, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (90, 200, 255), 3)
    cv2.imwrite(os.path.join(root, "colors", f"{i:06d}_color_0.jpg"), img)
info = {"version": "1.0.0", "date": "2026-11-27", "author": "unitree", "image": {"width": 544, "height": 448, "fps": 30.0}}
with open(os.path.join(root, "data.json"), "w") as f:
    f.write("{\n" + '"info": ' + json.dumps(info, indent=4) + ",\n" + '"text": ' + json.dumps({"goal": "pick up cube.", "desc": "synthetic test episode", "steps": ""}, indent=4) + ",\n" + '"data": [\n')
    f.write(",\n".join(json.dumps({"idx": i, "colors": {"color_0": f"colors/{i:06d}_color_0.jpg"}, "states": {}, "actions": {}}) for i in range(90)) + "\n]\n}")
print("wrote", root)
