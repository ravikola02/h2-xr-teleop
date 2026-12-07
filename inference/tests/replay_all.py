#!/usr/bin/env python3
"""Open-loop replay of recorded teleop episodes through the full client + a live policy server; one summary line each.

    python tests/replay_all.py --server-host 127.0.0.1 --server-port 8095 [--episodes 8 9 18] [-- extra client args]
Training episodes of kitting_h2_30 are marked (train); the others were never trained on.
"""
import argparse, contextlib, io, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference_h2r_lerobot as cli

TRAIN = {1, 2, 3, 7, 8, 9, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 33, 38, 39, 40, 41, 42, 43}
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=str(Path.home() / "dev/h2_teleop_data/raw/task"))
ap.add_argument("--server-host", default="127.0.0.1"); ap.add_argument("--server-port", default="8080")
ap.add_argument("--episodes", type=int, nargs="*")
ap.add_argument("--quiet", action="store_true")
a, extra = ap.parse_known_args()
extra = [x for x in extra if x != "--"]
eps = a.episodes or sorted(int(p.name[-4:]) for p in Path(a.raw).glob("episode_*"))
rows = []
for e in eps:
    d = Path(a.raw) / f"episode_{e:04d}"
    try:
        json.loads((d / "data.json").read_text())
    except Exception as ex:
        print(f"episode {e:2d}: skipped ({type(ex).__name__})"); continue
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if a.quiet else contextlib.nullcontext():
        st = cli.main(["--replay", str(d), "--server-host", a.server_host, "--server-port", str(a.server_port), "--auto-start"] + extra)
    r = dict(ep=e, train=e in TRAIN, q=st["queries"], ade=np.mean(st["ade_cm"]) if st["ade_cm"] else np.nan,
             fde=np.mean(st["fde_cm"]) if st["fde_cm"] else np.nan, grip=np.mean(st["grip_agree"]) * 100 if st["grip_agree"] else np.nan,
             ik=max(st["ik_pos_mm"]) if st["ik_pos_mm"] else np.nan, cuts=st.get("rot_cuts", 0), rej=st.get("ik_rejected", 0))
    rows.append(r)
    print(f"episode {e:2d} {'(train)' if r['train'] else '(held) '}: {r['q']} queries | pos err mean {r['ade']:.1f} cm, "
          f"chunk end {r['fde']:.1f} cm | gripper {r['grip']:.0f}% | IK worst {r['ik']:.1f} mm | rot cuts {r['cuts']} | IK rejects {r['rej']}", flush=True)
for name, sel in (("train", [r for r in rows if r["train"]]), ("held-out", [r for r in rows if not r["train"]])):
    if sel:
        print(f"ALL {name:8s} ({len(sel)} eps): pos err mean {np.nanmean([r['ade'] for r in sel]):.1f} cm, chunk end "
              f"{np.nanmean([r['fde'] for r in sel]):.1f} cm, gripper {np.nanmean([r['grip'] for r in sel]):.0f}%, "
              f"rot cuts {sum(r['cuts'] for r in sel)}, IK rejects {sum(r['rej'] for r in sel)}")
