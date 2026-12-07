"""Client for the h2r_il policy server (LeRobot async-inference gRPC protocol), without needing lerobot installed.

Server (on the GPU host, unchanged from the G1 / Dobot setups):
    cd ~/dev/h2r_il && .venv/bin/python -m h2r_il.policy_server --host=0.0.0.0 --port=8080

Same design as the G1 client's LeRobotPolicyServerClient (unitree_IL_lerobot/.../inference_h2r_lerobot.py):
Ready -> SendPolicyInstructions(RemotePolicyConfig) (blocks while the server loads the policy) -> per query
SendObservations(TimedObservation, must_go) + poll GetActions -> list[TimedAction] -> (T, 14) absolute actions.
The server does every policy-specific step (normalisation, relative -> absolute actions against the state we send, image
resize to the checkpoint's input shape), so this client only speaks the dataset contract (contract.STATE_NAMES).

What is different from the G1 client, so it runs on the robot's ~/remote_teleop env (needs only grpcio + torch):
  * the five protobuf messages are hand-encoded (two fields each), so no protobuf / generated stubs are needed;
  * when lerobot is not importable, TimedObservation / TimedAction / RemotePolicyConfig are stand-in dataclasses
    registered under their lerobot module path, so pickle writes exactly what the server's classes unpickle.
"""
from __future__ import annotations

import pickle
import sys
import time
import types
from dataclasses import dataclass, field
from typing import Any

import grpc
import numpy as np

from contract import STATE_NAMES

# ------------------------------------------------------------------------------------------------- pickled wire types
import os as _os

try:  # the real classes when lerobot is installed (host venvs); H2R_WIRE_STANDIN=1 forces the robot-side stand-ins
    if _os.environ.get("H2R_WIRE_STANDIN") == "1":
        raise ImportError("stand-ins forced")
    from lerobot.async_inference.helpers import RemotePolicyConfig, TimedAction, TimedObservation  # noqa: F401
    WIRE_TYPES = "lerobot"
except Exception:  # stand-ins with the same module path, class names and fields (lerobot 0.4-0.6)
    _mod = "lerobot.async_inference.helpers"

    @dataclass
    class TimedData:
        timestamp: float
        timestep: int

        def get_timestamp(self):
            return self.timestamp

        def get_timestep(self):
            return self.timestep

    @dataclass
    class TimedAction(TimedData):
        action: Any = None

        def get_action(self):
            return self.action

    @dataclass
    class TimedObservation(TimedData):
        observation: Any = None
        must_go: bool = False

        def get_observation(self):
            return self.observation

    @dataclass
    class RemotePolicyConfig:
        policy_type: str
        pretrained_name_or_path: str
        lerobot_features: dict
        actions_per_chunk: int
        device: str = "cpu"
        rename_map: dict = field(default_factory=dict)

    for _c in (TimedData, TimedAction, TimedObservation, RemotePolicyConfig):
        _c.__module__ = _mod
    for _name in ("lerobot", "lerobot.async_inference", _mod):
        sys.modules.setdefault(_name, types.ModuleType(_name))
    _m = sys.modules[_mod]
    _m.TimedData, _m.TimedAction, _m.TimedObservation, _m.RemotePolicyConfig = TimedData, TimedAction, TimedObservation, RemotePolicyConfig
    sys.modules["lerobot.async_inference"].helpers = _m
    sys.modules["lerobot"].async_inference = sys.modules["lerobot.async_inference"]
    WIRE_TYPES = "stand-in"


# ------------------------------------------------------------------------------------------------- protobuf by hand
# transport/services.proto: Observation{TransferState transfer_state = 1; bytes data = 2;}  Actions{bytes data = 1;}
# PolicySetup{bytes data = 1;}  Empty{}.   TransferState: BEGIN 1, MIDDLE 2, END 3.
def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _bytes_field(num: int, data: bytes) -> bytes:
    return _varint((num << 3) | 2) + _varint(len(data)) + data


def _enc_policy_setup(data: bytes) -> bytes:
    return _bytes_field(1, data)


def _enc_observation(state: int, data: bytes) -> bytes:
    return _varint((1 << 3) | 0) + _varint(state) + _bytes_field(2, data)


def _dec_bytes_field1(buf: bytes) -> bytes:
    """Field 1 (bytes) of an Actions / PolicySetup message; b'' when absent."""
    i, n = 0, len(buf)
    while i < n:
        key, shift = 0, 0
        while True:
            b = buf[i]; i += 1; key |= (b & 0x7F) << shift; shift += 7
            if not b & 0x80:
                break
        num, wt = key >> 3, key & 7
        if wt == 0:
            while buf[i] & 0x80:
                i += 1
            i += 1
        elif wt == 2:
            ln, shift = 0, 0
            while True:
                b = buf[i]; i += 1; ln |= (b & 0x7F) << shift; shift += 7
                if not b & 0x80:
                    break
            if num == 1:
                return bytes(buf[i:i + ln])
            i += ln
        else:
            raise ValueError(f"unexpected protobuf wire type {wt}")
    return b""


CHUNK = 2 * 1024 * 1024          # lerobot transport CHUNK_SIZE
MAX_MSG = 4 * 1024 * 1024        # lerobot transport MAX_MESSAGE_SIZE
_SVC = "/transport.AsyncInference/"
_ident = lambda b: b             # noqa: E731

# image keys per policy type: groot keeps the dataset keys, pi0/pi05 use their own (pre-applied, see the G1 client:
# the server indexes policy image features by the observation's keys BEFORE its rename step runs)
POLICY_IMAGE_KEYS = {
    "groot": {"head": "head", "wrist_left": "wrist_left", "wrist_right": "wrist_right"},
    "pi0": {"head": "base_0_rgb", "wrist_left": "left_wrist_0_rgb", "wrist_right": "right_wrist_0_rgb"},
    "pi05": {"head": "base_0_rgb", "wrist_left": "left_wrist_0_rgb", "wrist_right": "right_wrist_0_rgb"},
}


class H2RPolicyClient:
    def __init__(self, host: str, port: int, policy_path: str, policy_type: str = "groot", device: str = "cuda",
                 actions_per_chunk: int = 40, image_shapes: dict[str, tuple] | None = None, timeout_s: float = 30.0,
                 log=print):
        self.address = f"{host}:{port}"
        self.policy_path, self.policy_type, self.device = policy_path, policy_type, device
        self.actions_per_chunk = int(actions_per_chunk)
        self.timeout_s = float(timeout_s)
        self.log = log
        self.keys = POLICY_IMAGE_KEYS.get(policy_type, POLICY_IMAGE_KEYS["groot"])
        shapes = image_shapes or {"head": (306, 544, 3), "wrist_left": (360, 640, 3), "wrist_right": (360, 640, 3)}
        self.features = {"observation.state": {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)}}
        for cam, k in self.keys.items():
            self.features[f"observation.images.{k}"] = {"dtype": "image", "shape": tuple(shapes[cam]),
                                                       "names": ["height", "width", "channels"], "info": {"is_depth_map": False}}
        self.channel = grpc.insecure_channel(self.address, options=[("grpc.max_receive_message_length", MAX_MSG),
                                                                    ("grpc.max_send_message_length", MAX_MSG)])
        self._ready = self.channel.unary_unary(_SVC + "Ready", request_serializer=_ident, response_deserializer=_ident)
        self._setup = self.channel.unary_unary(_SVC + "SendPolicyInstructions", request_serializer=_ident, response_deserializer=_ident)
        self._send = self.channel.stream_unary(_SVC + "SendObservations", request_serializer=_ident, response_deserializer=_ident)
        self._get = self.channel.unary_unary(_SVC + "GetActions", request_serializer=_ident, response_deserializer=_ident)
        self.timestep = 0
        self.query_index = 0
        self.last_exchange: dict | None = None
        self.stats = {"bytes": 0, "send_s": 0.0, "infer_s": 0.0}

    # ----------------------------------------------------------------------------------------------- setup
    def connect(self, ready_timeout_s: float = 10.0):
        """Handshake + policy load. Blocks until the server has the policy on its device (GR00T ~20-60 s, pi0.5 ~2 min)."""
        self._ready(b"", timeout=ready_timeout_s)
        cfg = RemotePolicyConfig(policy_type=self.policy_type, pretrained_name_or_path=self.policy_path,
                                 lerobot_features=self.features, actions_per_chunk=self.actions_per_chunk,
                                 device=self.device, rename_map={})
        self.log(f"[POLICY] server {self.address}: loading {self.policy_type} {self.policy_path} on {self.device} "
                 f"(wire types: {WIRE_TYPES}) -- blocks until loaded; the robot has not moved")
        t0 = time.time()
        self._setup(_enc_policy_setup(pickle.dumps(cfg)))
        self.log(f"[POLICY] loaded in {time.time() - t0:.1f}s; {self.actions_per_chunk} actions per chunk")

    def ping(self) -> bool:
        try:
            self._ready(b"", timeout=5.0)
            return True
        except grpc.RpcError as e:
            self.log(f"[POLICY] ping failed: {e}")
            return False

    # ----------------------------------------------------------------------------------------------- query
    def get_action(self, state14: np.ndarray, images: dict[str, np.ndarray], task: str) -> np.ndarray:
        """state14 in the dataset contract; images {'head','wrist_left','wrist_right'} RGB uint8 (contract.prepare_image).
        -> (T, 14) ABSOLUTE actions in the same frame as state14 (the server adds its relative prediction to it)."""
        state14 = np.asarray(state14, np.float32).reshape(-1)
        if state14.shape != (14,) or not np.all(np.isfinite(state14)):
            raise ValueError(f"bad state14: {state14}")
        values: dict[str, Any] = {n: float(v) for n, v in zip(STATE_NAMES, state14)}
        for cam, k in self.keys.items():
            values[k] = np.ascontiguousarray(images[cam], dtype=np.uint8)
        values["task"] = task
        self.timestep += self.actions_per_chunk
        obs = TimedObservation(timestamp=time.time(), timestep=self.timestep, observation=values, must_go=True)
        buf = pickle.dumps(obs)
        t0 = time.time()
        self._send(self._chunks(buf), timeout=self.timeout_s)
        t1 = time.time()
        acts = self._poll()
        t2 = time.time()
        self.stats["bytes"] = len(buf); self.stats["send_s"] = t1 - t0; self.stats["infer_s"] = t2 - t1
        self.query_index += 1
        self.last_exchange = {"query_index": self.query_index, "state14": state14.copy(), "actions": acts.copy(),
                              "images": {c: values[k] for c, k in self.keys.items()}, **self.stats}
        return acts

    def _chunks(self, buf: bytes):
        n, sent = len(buf), 0
        while sent < n:
            state = 3 if sent + CHUNK >= n else (1 if sent == 0 else 2)
            part = buf[sent:sent + CHUNK]
            yield _enc_observation(state, part)
            sent += len(part)

    def _poll(self) -> np.ndarray:
        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            data = _dec_bytes_field1(self._get(b"", timeout=self.timeout_s))
            if data:
                timed = sorted(pickle.loads(data), key=lambda a: a.get_timestep())  # nosec - our own server
                rows = []
                for a in timed:
                    x = a.get_action()
                    x = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
                    rows.append(np.asarray(x, np.float32).reshape(-1))
                acts = np.stack(rows)
                if acts.shape[1] != 14 or not np.all(np.isfinite(acts)):
                    raise RuntimeError(f"policy returned a bad chunk: shape {acts.shape}, finite {np.isfinite(acts).all()}")
                return acts
            time.sleep(0.01)
        raise TimeoutError(f"no actions from {self.address} within {self.timeout_s:.0f}s")

    def close(self):
        self.channel.close()
