"""H2 + Dex1 forward kinematics from the URDF (numpy only) -> head-camera OPTICAL frame.

Frames
  torso        common base of both arms and the head (waist joints cancel out)
  camera       URDF link `camera` on head_yaw_link (xyz 0.08667 0.03 0.0099, rpy 0): ROS body axes x fwd, y left, z up.
               y = +0.03 => the LEFT eye of the stereo head -> raw color_0.
  optical      camera rotated to x right, y down, z forward  (R_cam_opt columns = optical axes in camera axes)
  grasp point  midpoint of the Dex1 jaw tips = dex1_base + (0.132, 0, 0) (fingers slide symmetrically along +-y,
               so the midpoint does not depend on the opening) -- analogue of the human set's grasp point.
  hand frame   human exporter roles: z = approach (dex1 +x), y = jaw/closing axis (dex1 +y), x = y cross z.

Raw body.qpos (35): legs 0-11, waist 12-14, left arm 15-21, right arm 22-28, head 29-30 (pitch, yaw), 31-34 unused.
"""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as Rot

# h2r inference copy: identical to the dataset build's h2_fk.py (md5 0ea9a663ca52d35f36b9674d83342a15,
# outputs/validation/kitting_h2_cotrain_20261130/h2_30) except that the URDF resolves to the copy shipped in assets/.
import os as _os
URDF = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "assets", "h2_dex1_v2.urdf")
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
HEAD_IDX = {"head_pitch_joint": 29, "head_yaw_joint": 30}
R_CAM_OPT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)     # columns: x_opt=-y_cam, y_opt=-z_cam, z_opt=x_cam
GRASP_IN_DEX1 = np.array([0.132, 0.0, 0.0])


def _origin(j):
    o = j.find("origin")
    xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
    rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()])
    T = np.eye(4); T[:3, :3] = Rot.from_euler("xyz", rpy).as_matrix(); T[:3, 3] = xyz
    return T


class H2FK:
    def __init__(self, urdf=URDF):
        r = ET.parse(urdf).getroot()
        self.j = {}
        for j in r.findall("joint"):
            ax = j.find("axis")
            self.j[j.find("child").get("link")] = dict(
                name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), T=_origin(j),
                axis=np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.zeros(3))

    def chain(self, link, base="torso_link"):
        out = []
        while link != base:
            out.append(self.j[link]); link = self.j[link]["parent"]
        return out[::-1]

    def T(self, link, q, base="torso_link"):
        """q: dict joint_name -> angle (missing = 0). Returns 4x4 base_T_link."""
        M = np.eye(4)
        for jt in self.chain(link, base):
            M = M @ jt["T"]
            if jt["type"] in ("revolute", "continuous"):
                R = np.eye(4); R[:3, :3] = Rot.from_rotvec(jt["axis"] * q.get(jt["name"], 0.0)).as_matrix(); M = M @ R
        return M

    @staticmethod
    def qdict(body_qpos, left_arm=None, right_arm=None):
        b = np.asarray(body_qpos, float)
        la = b[15:22] if left_arm is None else left_arm
        ra = b[22:29] if right_arm is None else right_arm
        q = {f"left_{n}_joint": v for n, v in zip(ARM, la)}
        q.update({f"right_{n}_joint": v for n, v in zip(ARM, ra)})
        q.update({k: b[i] for k, i in HEAD_IDX.items()})
        return q

    def optical_T(self, q):
        """torso_T_optical (left eye)."""
        T = self.T("camera", q).copy(); T[:3, :3] = T[:3, :3] @ R_CAM_OPT
        return T

    def grasp_in_optical(self, q, side="left"):
        """-> (p (3,), R_hand (3,3)) of the grasp point / hand frame in the left-eye optical frame."""
        Toc = np.linalg.inv(self.optical_T(q))
        Td = Toc @ self.T(f"{side}_dex1_base_link", q)
        p = Td[:3, :3] @ GRASP_IN_DEX1 + Td[:3, 3]
        x, y, z = Td[:3, 0], Td[:3, 1], Td[:3, 2]
        R_hand = np.stack([np.cross(y, x), y, x], 1)     # z=approach(x_dex1), y=jaw(y_dex1), x=y cross z
        return p, R_hand

    def point_in_optical(self, q, link, offset=(0, 0, 0)):
        Toc = np.linalg.inv(self.optical_T(q)); T = Toc @ self.T(link, q)
        return T[:3, :3] @ np.asarray(offset, float) + T[:3, 3]
