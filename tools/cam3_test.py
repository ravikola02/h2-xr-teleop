import time, os, sys, cv2
from teleimager.client import TeleImageClient
cfg, ok = TeleImageClient.scan("192.168.123.162")
print("config from server:", ok, flush=True)
for topic in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
    c = cfg[topic]
    if not c.get("enable_zmq"):
        print(topic, "disabled"); continue
    cli = TeleImageClient(topic, server_host="192.168.123.162", zmq_port=c["zmq_port"], request_bgr=True)
    n, t, last = 0, time.time(), None
    while time.time() - t < 3:
        f = cli.get_frame()
        if f is not None and f.bgr is not None and f is not last:
            n += 1; last = f
        time.sleep(0.005)
    print(f"RESULT {topic:20s} port {c['zmq_port']}: {n} frames in 3 s, shape {None if last is None else last.bgr.shape}", flush=True)
    if last is not None and topic != "head_camera":
        cv2.imwrite(f"zmq_{topic}.jpg", last.bgr)
    cli.close()
sys.stdout.flush(); os._exit(0)
