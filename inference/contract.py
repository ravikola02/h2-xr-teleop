"""The H2R data contract of the H2 kitting cotrain datasets (kitting_h2_30, kitting_grasp_ema164_bingrip_h2_30).

Everything here mirrors outputs/validation/kitting_h2_cotrain_20261130/h2_30/convert_robot.py, the script that turned the
H2 teleop recordings into training data. If that script changes, change this file with it.

    state / action (14)  [L grasp xyz, L rpy, R grasp xyz, R rpy, L gripper, R gripper]
        position   Dex1 jaw-tip midpoint (dex1_base + 0.132 m along the fingers) by URDF FK (assets/h2_dex1_v2.urdf)
        frame      head LEFT-eye OPTICAL frame of the same URDF (x right, y down, z forward), live head joints applied
        rotation   hand roles z = approach (dex1 +x), y = jaw (dex1 +y), x = y cross z, roll 0 about z,
                   scipy intrinsic as_euler("XYZ")
        gripper    measured Dex1 position (5.2 open ... ~3.4 on the part, 0 on nothing) through hysteresis
                   (closed below 4.3, open again above 4.8);  1 = OPEN, 0 = CLOSED.  Right gripper pinned 1.
    timing     robot episodes were time-warped by 2.266 (each training step = 2.266 recorded frames at 30 fps), so one
               policy step is 2.266 / 30 s = 75.5 ms of robot time at the recorded speed.
    cameras    head        <- head LEFT eye (544x448 fisheye), bottom-aligned 16:9 crop (rows 142..448) -> 1280x720
               wrist_left  <- left wrist  (640x480), centre 16:9 crop (rows 60..420) -> 1280x720
               wrist_right <- right wrist (640x480), same.            The policy sees RGB (cameras deliver BGR).

Only numpy / scipy / cv2: runs on the robot, on the host, and in the offline tests.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from h2_fk import H2FK, GRASP_IN_DEX1

STATE_NAMES = [
    "left.eef.x", "left.eef.y", "left.eef.z", "left.eef.roll", "left.eef.pitch", "left.eef.yaw",
    "right.eef.x", "right.eef.y", "right.eef.z", "right.eef.roll", "right.eef.pitch", "right.eef.yaw",
    "left.gripper", "right.gripper",
]
TASK = "pick the black object and place it inside the box"
DATA_FPS = 30.0
TIME_WARP = 2.266                      # robot_convert_meta.json time_warp_factor (fixed for h2_18/h2_27/h2_30)
ROLL_DEG = {"left": 0.0, "right": 0.0}  # robot_transform.orientation roll about z per slot

# Dex1 gripper (rad of the motor): measured position thresholds used to binarise, and the command range
GRIP_CLOSE_BELOW, GRIP_OPEN_ABOVE = 4.3, 4.8
DEX1_Q_CLOSED, DEX1_Q_OPEN = 0.0, 5.4
# Dex1_1_Gripper_Controller maps its input value linearly [5, 7] -> motor q [0, 5.4]
DEX1_IN_CLOSED, DEX1_IN_OPEN = 5.0, 7.0

HEAD_EYE_W = 544                       # one eye of the binocular head image (1088x448 side by side)
OUT_W, OUT_H = 1280, 720

# Raw H2 body vector (35 motors, = lowstate order = recorded states.body.qpos)
LEFT_ARM, RIGHT_ARM, HEAD = slice(15, 22), slice(22, 29), slice(29, 31)


# ---------------------------------------------------------------------------------------------------------- rotations
def hand_to_dex1(R_hand: np.ndarray) -> np.ndarray:
    """Hand-role frame (cols x=y cross z, y=jaw, z=approach) -> dex1_base axes (x=approach, y=jaw, z=x cross y).
    Inverse of h2_fk.grasp_in_optical: R_hand = [cross(y_d, x_d), y_d, x_d] = [-z_d, y_d, x_d]."""
    return np.stack([R_hand[:, 2], R_hand[:, 1], -R_hand[:, 0]], 1)


def dex1_to_hand(R_dex1: np.ndarray) -> np.ndarray:
    x, y = R_dex1[:, 0], R_dex1[:, 1]
    return np.stack([np.cross(y, x), y, x], 1)


def _roll(side: str) -> Rot:
    return Rot.from_euler("z", ROLL_DEG[side], degrees=True)


def pose_to6(p: np.ndarray, R_hand: np.ndarray, side: str) -> np.ndarray:
    """(grasp point, hand-role rotation) in the optical frame -> [x y z roll pitch yaw] as in the dataset."""
    return np.concatenate([p, (Rot.from_matrix(R_hand) * _roll(side)).as_euler("XYZ")])


def six_to_pose(v6: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of pose_to6: -> (grasp point, hand-role rotation) in the optical frame."""
    R = (Rot.from_euler("XYZ", np.asarray(v6[3:6], float)) * _roll(side).inv()).as_matrix()
    return np.asarray(v6[:3], float), R


# ----------------------------------------------------------------------------------------------------------- gripper
class GripperBinarizer:
    """Measured Dex1 position -> 1 (open) / 0 (closed) with the dataset's hysteresis. Starts open, like the converter."""

    def __init__(self):
        self.s = 1.0

    def reset(self, s: float = 1.0):
        self.s = float(s)

    def __call__(self, q: float) -> float:
        if not np.isfinite(q):
            return self.s
        if self.s == 1.0 and q < GRIP_CLOSE_BELOW:
            self.s = 0.0
        elif self.s == 0.0 and q > GRIP_OPEN_ABOVE:
            self.s = 1.0
        return self.s


def gripper_to_dex1_input(g: float) -> float:
    """Policy gripper (1 = open, 0 = closed, may be fractional) -> Dex1_1_Gripper_Controller input value."""
    g = float(np.clip(g if np.isfinite(g) else 1.0, 0.0, 1.0))
    return DEX1_IN_CLOSED + g * (DEX1_IN_OPEN - DEX1_IN_CLOSED)


# ------------------------------------------------------------------------------------------------------- kinematics
class H2Contract:
    """Joint space <-> the 14-D policy space, through the dataset's own FK."""

    def __init__(self, fk: H2FK | None = None):
        self.fk = fk or H2FK()

    def qdict(self, body35, left_arm=None, right_arm=None):
        return self.fk.qdict(body35, left_arm, right_arm)

    def optical_T(self, body35) -> np.ndarray:
        """torso_T_optical for the head joints in body35."""
        return self.fk.optical_T(self.fk.qdict(body35))

    def arm_poses6(self, body35, left_arm=None, right_arm=None) -> np.ndarray:
        """-> (12,) [L xyz rpy, R xyz rpy] in the optical frame."""
        q = self.fk.qdict(body35, left_arm, right_arm)
        out = []
        for side in ("left", "right"):
            p, R = self.fk.grasp_in_optical(q, side)
            out.append(pose_to6(p, R, side))
        return np.concatenate(out)

    def state14(self, body35, grip_left: float, grip_right: float = 1.0, left_arm=None, right_arm=None) -> np.ndarray:
        """grip_* are already binarised (1 = open)."""
        return np.concatenate([self.arm_poses6(body35, left_arm, right_arm), [grip_left, grip_right]]).astype(np.float32)

    def targets_torso(self, a14: np.ndarray, body35) -> tuple[np.ndarray, np.ndarray]:
        """Policy action row -> 4x4 grasp-frame targets (dex1 axes, origin at the grasp point) in the TORSO frame,
        using the head pose in body35 (the head pose the observation was taken with)."""
        T_to = self.optical_T(body35)
        out = []
        for side, sl in (("left", slice(0, 6)), ("right", slice(6, 12))):
            p, R_hand = six_to_pose(a14[sl], side)
            T = np.eye(4)
            T[:3, :3] = T_to[:3, :3] @ hand_to_dex1(R_hand)
            T[:3, 3] = T_to[:3, :3] @ p + T_to[:3, 3]
            out.append(T)
        return out[0], out[1]

    def grasp_torso(self, body35, side: str, arm7=None) -> np.ndarray:
        """FK grasp frame (dex1 axes at the grasp point) in the torso frame, for checks."""
        q = self.fk.qdict(body35, *(arm7, None) if side == "left" else (None, arm7))
        Td = self.fk.T(f"{side}_dex1_base_link", q).copy()
        Td[:3, 3] = Td[:3, :3] @ GRASP_IN_DEX1 + Td[:3, 3]
        return Td


# ----------------------------------------------------------------------------------------------------------- images
def _crop16x9(img: np.ndarray, bottom: bool) -> np.ndarray:
    h, w = img.shape[:2]
    ch = int(round(w * 9 / 16))
    y0 = h - ch if bottom else (h - ch) // 2
    return img[y0:y0 + ch]


def head_left_eye(head_img: np.ndarray) -> np.ndarray:
    """Binocular head frame (1088x448, left|right) -> left eye. A single-eye frame passes through."""
    return head_img[:, :HEAD_EYE_W] if head_img.shape[1] >= 2 * HEAD_EYE_W else head_img


def prepare_image(img_bgr: np.ndarray, cam: str, wire: str = "native") -> np.ndarray:
    """Camera frame (BGR, as teleimager / the recordings deliver it) -> RGB crop as the policy saw it in training.

    cam   'head' (binocular or left-eye frame) | 'wrist_left' | 'wrist_right'
    wire  'native' sends the 16:9 crop at camera resolution (the policy server resizes it to the checkpoint's 1280x720
          with bilinear interpolation: 4x less data over WiFi); '720p' resizes here with Lanczos, exactly like the
          converter.
    """
    import cv2

    if cam == "head":
        img_bgr = head_left_eye(img_bgr)
    crop = _crop16x9(img_bgr, bottom=(cam == "head"))
    if wire == "720p":
        crop = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
    return np.ascontiguousarray(crop[:, :, ::-1])
