"""Front-camera ArUco cue and real-time map-node prediction utilities.

Step 3.6 scope:
- consume front-camera ArUco detections without updating ArucoMarkerMemory;
- update preview tracks and persistent ArUco Marker Prediction in real time;
- estimate marker position from camera intrinsics + marker size via solvePnP when possible;
- snap every estimated world coordinate to one of the predefined map/grid nodes,
  because actual ArUco markers are generated/placed on nodes;
- keep prediction records separate from confirmed ArucoMarkerMemory;
- do NOT change DFS decisions yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .map_graph import GLOBAL_DIRS, GLOBAL_DIR_TO_VEC, yaw_to_global_dir


@dataclass
class FrontArucoCue:
    """Current/stabilized cue produced from the front camera.

    ``relative_dir`` remains one of left/front/right because Step 4 may use it
    as a DFS priority hint.  ``sector`` and ``global_dir`` are for prediction
    visualization.  For left/right sectors, ``global_dir`` is diagonal such as
    NW/NE/SW/SE rather than a pure E/N/W/S axis when using heuristic fallback.
    """

    marker_id: int
    relative_dir: str              # left | front | right, for future DFS bias
    sector: str                    # front_left | front | front_right
    global_dir: str                # N/E/S/W or diagonal NE/NW/SE/SW for prediction
    center_x: float
    center_y: float
    x_norm: float
    area_px: float
    score: float
    stable_count: int
    first_seen_frame: int
    last_seen_frame: int
    active: bool
    candidate_node_keys: List[str] = field(default_factory=list)
    best_node_key: str = ""
    already_found: bool = False

    # Pose-estimation metadata. These are filled when real-time or node-only
    # pose estimation succeeds.
    prediction_method: str = "preview"
    estimated_distance_m: float = 0.0
    estimated_forward_m: float = 0.0
    estimated_lateral_m: float = 0.0
    estimated_world_x: float = 0.0
    estimated_world_y: float = 0.0
    pnp_success: bool = False


@dataclass
class PredictedMarkerRecord:
    """Persistent front-camera prediction memory.

    This is deliberately separate from ArucoMarkerMemory.  It is a visual/debug
    prediction, not a confirmed marker-to-node binding.  Records are updated
    in real time, but their positions are snapped to predefined map/grid nodes.
    """

    marker_id: int
    relative_dir: str
    sector: str
    global_dir: str
    candidate_node_keys: List[str]
    best_node_key: str
    score: float
    confidence: float
    first_pred_frame: int
    last_seen_frame: int
    seen_count: int = 1
    stable_count: int = 1
    already_found: bool = False
    active_now: bool = False
    last_x_norm: float = 0.5
    last_area_px: float = 0.0

    # Pose-based prediction metadata.
    prediction_method: str = "heuristic"
    estimated_distance_m: float = 0.0
    estimated_forward_m: float = 0.0
    estimated_lateral_m: float = 0.0
    estimated_world_x: float = 0.0
    estimated_world_y: float = 0.0
    source_node_key: str = ""
    pnp_success: bool = False


class FrontArucoCueManager:
    """Track front-camera ArUco detections and persistent node predictions.

    Two layers are kept:

    1. ``_tracks``: short-lived per-marker preview tracks. These update every
       frame and are drawn on the front camera panel.
    2. ``predicted_records``: persistent map records. In the default Step 3.6
       mode these are also updated every frame, but the estimated position is
       always snapped to a predefined grid/map node.
    """

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.cue_cfg = cfg.get("front_cue", {}) or {}
        self.pose_cfg = cfg.get("front_pose_estimation", {}) or {}

        self.enabled = bool(self.cue_cfg.get("enabled", True))
        self.stable_frames = int(self.cue_cfg.get("stable_frames", 3))
        self.stale_frames = int(self.cue_cfg.get("stale_frames", 15))
        self.center_deadband_ratio = float(self.cue_cfg.get("center_deadband_ratio", 0.20))
        self.prefer_unseen_only = bool(self.cue_cfg.get("prefer_unseen_only", True))
        self.max_prediction_steps = int(self.cue_cfg.get("max_prediction_steps", 3))
        self.area_score_scale = float(self.cue_cfg.get("area_score_scale", 400.0))
        self.center_weight = float(self.cue_cfg.get("center_weight", 0.70))
        self.area_weight = float(self.cue_cfg.get("area_weight", 1.00))
        self.stable_weight = float(self.cue_cfg.get("stable_weight", 0.60))
        self.unseen_bonus = float(self.cue_cfg.get("unseen_bonus", 2.00))
        self.seen_penalty = float(self.cue_cfg.get("seen_penalty", -3.00))
        self.image_width_fallback = float(self.cue_cfg.get("image_width_fallback", 640.0))

        self.persist_predictions = bool(self.cue_cfg.get("persist_predictions", True))
        self.keep_confirmed_predictions = bool(self.cue_cfg.get("keep_confirmed_predictions", True))
        self.max_persistent_records = int(self.cue_cfg.get("max_persistent_records", 50))

        # Pose-based prediction options.
        self.pose_enabled = bool(self.pose_cfg.get("enabled", True))
        self.node_only_prediction = bool(self.pose_cfg.get("prediction_only_when_node_centered", False))
        self.marker_size_m = float(self.pose_cfg.get("marker_size_m", 0.50))
        self.max_valid_distance_m = float(self.pose_cfg.get("max_valid_distance_m", 8.0))
        self.min_valid_distance_m = float(self.pose_cfg.get("min_valid_distance_m", 0.05))
        self.fallback_to_heuristic = bool(self.pose_cfg.get("fallback_to_heuristic", True))
        self.pose_confidence_distance_m = float(self.pose_cfg.get("confidence_distance_m", 5.0))
        self.candidate_neighbor_radius = int(self.pose_cfg.get("candidate_neighbor_radius", 0))
        self.snap_pose_prediction_to_map_node = bool(self.pose_cfg.get("snap_pose_prediction_to_map_node", True))

        cam_body = self.pose_cfg.get("camera_to_body", {}) or {}
        # Translation from robot/body origin to camera origin in body coordinates:
        # [forward, left, up].  Only forward/left matter for the 2D map.
        self.camera_translation_body_m = tuple(float(v) for v in cam_body.get("translation_m", [0.0, 0.0, 0.0]))
        if len(self.camera_translation_body_m) < 3:
            self.camera_translation_body_m = (0.0, 0.0, 0.0)
        # Optional residual mounting rotation applied after the default OpenCV
        # camera -> robot body mapping.  Keep [0,0,0] for a normal front camera.
        self.camera_rotation_rpy_deg = tuple(float(v) for v in cam_body.get("rotation_rpy_deg", [0.0, 0.0, 0.0]))
        if len(self.camera_rotation_rpy_deg) < 3:
            self.camera_rotation_rpy_deg = (0.0, 0.0, 0.0)

        self._tracks: Dict[int, FrontArucoCue] = {}
        self.predicted_records: Dict[int, PredictedMarkerRecord] = {}
        self.active_cues: List[FrontArucoCue] = []
        self.best_cue: Optional[FrontArucoCue] = None
        self.last_update_frame: int = -1
        self.last_reason: str = "not_started"
        self.last_commit_reason: str = "not_committed_yet"
        self.last_commit_frame: int = -1

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------
    def reset(self, reason: str = "reset", clear_predictions: bool = False) -> None:
        self._tracks.clear()
        self.active_cues = []
        self.best_cue = None
        self.last_reason = reason
        if clear_predictions:
            self.predicted_records.clear()

    def attach_image_size_to_observations(self, result, image_shape) -> None:
        """Attach front-image width/height metadata to ArUco observations in-place."""
        if result is None or image_shape is None:
            return
        h, w = int(image_shape[0]), int(image_shape[1])
        for obs in list(getattr(result, "observations", []) or []):
            try:
                setattr(obs, "image_width", w)
                setattr(obs, "image_height", h)
            except Exception:
                pass

    def _relative_dir_from_x(self, x_norm: float) -> str:
        half_deadband = max(0.0, min(0.49, self.center_deadband_ratio * 0.5))
        left_thr = 0.5 - half_deadband
        right_thr = 0.5 + half_deadband
        if x_norm < left_thr:
            return "left"
        if x_norm > right_thr:
            return "right"
        return "front"

    def _sector_from_relative_dir(self, relative_dir: str) -> str:
        if relative_dir == "left":
            return "front_left"
        if relative_dir == "right":
            return "front_right"
        return "front"

    def _left_of_global(self, global_dir: str) -> str:
        idx = GLOBAL_DIRS.index(global_dir)
        return GLOBAL_DIRS[(idx + 1) % len(GLOBAL_DIRS)]

    def _right_of_global(self, global_dir: str) -> str:
        idx = GLOBAL_DIRS.index(global_dir)
        return GLOBAL_DIRS[(idx - 1) % len(GLOBAL_DIRS)]

    def _combine_dirs(self, a: str, b: str) -> str:
        parts = []
        for d in ("N", "S", "E", "W"):
            if d == a or d == b:
                parts.append(d)
        return "".join(parts) if parts else a

    def _global_prediction_dir(self, yaw: float, relative_dir: str) -> str:
        """Heuristic bearing used when pose estimation is unavailable."""
        front = yaw_to_global_dir(float(yaw))
        if relative_dir == "front":
            return front
        if relative_dir == "left":
            return self._combine_dirs(front, self._left_of_global(front))
        if relative_dir == "right":
            return self._combine_dirs(front, self._right_of_global(front))
        return front

    def _prediction_vector(self, global_dir: str) -> Tuple[float, float]:
        if global_dir in GLOBAL_DIR_TO_VEC:
            return GLOBAL_DIR_TO_VEC[global_dir]
        vx = 0.0
        vy = 0.0
        for d in str(global_dir):
            dx, dy = GLOBAL_DIR_TO_VEC.get(d, (0.0, 0.0))
            vx += dx
            vy += dy
        return vx, vy

    def _center_score(self, x_norm: float, relative_dir: str) -> float:
        if relative_dir == "front":
            return max(0.0, 1.0 - abs(x_norm - 0.5) * 2.0)
        if relative_dir == "left":
            return max(0.0, min(1.0, (0.5 - x_norm) * 2.0))
        if relative_dir == "right":
            return max(0.0, min(1.0, (x_norm - 0.5) * 2.0))
        return 0.0

    def _score(self, area_px: float, x_norm: float, relative_dir: str, stable_count: int, already_found: bool) -> float:
        area_norm = min(1.0, max(0.0, float(area_px) / max(self.area_score_scale, 1.0)))
        stable_norm = min(1.0, max(0.0, float(stable_count) / max(self.stable_frames, 1)))
        score = 0.0
        score += self.area_weight * area_norm
        score += self.center_weight * self._center_score(x_norm, relative_dir)
        score += self.stable_weight * stable_norm
        score += self.seen_penalty if already_found else self.unseen_bonus
        return float(score)

    def _parse_node_key_xy(self, node_key: str) -> Tuple[float, float] | None:
        try:
            body = str(node_key).replace("N:", "", 1)
            xs, ys = body.split(",", 1)
            return float(xs), float(ys)
        except Exception:
            return None

    def _base_node_xy(self, pose, planner, node_key: str = "") -> Tuple[str, float, float]:
        topo = getattr(planner, "map", None)
        current_key = str(node_key or getattr(planner, "current_node_key", "") or "")
        if topo is not None and current_key in getattr(topo, "nodes", {}):
            node = topo.nodes[current_key]
            return current_key, float(node.x), float(node.y)
        if current_key:
            xy = self._parse_node_key_xy(current_key)
            if xy is not None:
                return current_key, xy[0], xy[1]

        if topo is not None and hasattr(topo, "key_from_xy"):
            key = topo.key_from_xy(float(pose.x), float(pose.y))
            xy = self._parse_node_key_xy(key)
            if xy is not None:
                return key, xy[0], xy[1]

        return "", float(pose.x), float(pose.y)

    def _candidate_nodes_heuristic(self, pose, planner, global_prediction_dir: str, node_key: str = "") -> List[str]:
        """Generate candidate node keys along a cardinal or diagonal bearing."""
        topo = getattr(planner, "map", None)
        if topo is None:
            return []

        _base_key, base_x, base_y = self._base_node_xy(pose, planner, node_key=node_key)
        vx, vy = self._prediction_vector(global_prediction_dir)
        step_x = float(getattr(topo, "grid_dx", 1.0)) if abs(vx) > 1e-9 else 0.0
        step_y = float(getattr(topo, "grid_dy", 1.0)) if abs(vy) > 1e-9 else 0.0
        sx = 1.0 if vx > 0 else (-1.0 if vx < 0 else 0.0)
        sy = 1.0 if vy > 0 else (-1.0 if vy < 0 else 0.0)

        out: List[str] = []
        for step_idx in range(1, max(1, self.max_prediction_steps) + 1):
            x = base_x + sx * step_x * step_idx
            y = base_y + sy * step_y * step_idx
            if hasattr(topo, "xy_is_outside_grid") and topo.xy_is_outside_grid(
                x,
                y,
                margin=float(getattr(topo, "grid_snap_tolerance_m", 0.35)) * 0.2,
            ):
                break
            try:
                key = topo.key_from_xy(x, y)
            except Exception:
                key = f"N:{x:.2f},{y:.2f}"
            if key not in out:
                out.append(key)
        return out

    # ------------------------------------------------------------------
    # Pose estimation helpers
    # ------------------------------------------------------------------
    def _camera_matrix(self, image_width: float, image_height: float) -> np.ndarray:
        cam_cfg = self.pose_cfg.get("camera_matrix", {}) or {}
        fx = float(cam_cfg.get("fx", 0.0) or 0.0)
        fy = float(cam_cfg.get("fy", 0.0) or 0.0)
        cx = float(cam_cfg.get("cx", 0.0) or 0.0)
        cy = float(cam_cfg.get("cy", 0.0) or 0.0)

        w = max(float(image_width or self.image_width_fallback), 1.0)
        h = max(float(image_height or (w * 0.75)), 1.0)

        # If fx/fy are not calibrated yet, approximate from FOV for simulation.
        if fx <= 0.0 or fy <= 0.0:
            fov_x_deg = float(self.pose_cfg.get("fov_x_deg", 60.0))
            fov_y_deg = float(self.pose_cfg.get("fov_y_deg", 0.0) or 0.0)
            fx = w / (2.0 * math.tan(math.radians(max(1.0, fov_x_deg)) * 0.5))
            if fov_y_deg > 0.0:
                fy = h / (2.0 * math.tan(math.radians(max(1.0, fov_y_deg)) * 0.5))
            else:
                fy = fx
        if cx <= 0.0:
            cx = w * 0.5
        if cy <= 0.0:
            cy = h * 0.5
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _dist_coeffs(self) -> np.ndarray:
        coeffs = self.pose_cfg.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0])
        if coeffs is None:
            coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]
        arr = np.asarray(coeffs, dtype=np.float64).reshape(-1, 1)
        return arr

    def _rpy_matrix(self, roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
        """Return Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
        r = math.radians(roll_deg)
        p = math.radians(pitch_deg)
        y = math.radians(yaw_deg)
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
        return rz @ ry @ rx

    def _solve_marker_tvec(self, obs) -> Tuple[bool, np.ndarray, str]:
        if not self.pose_enabled:
            return False, np.zeros((3,), dtype=np.float64), "pose_disabled"
        if self.marker_size_m <= 0.0:
            return False, np.zeros((3,), dtype=np.float64), "invalid_marker_size"
        corners = np.asarray(getattr(obs, "corners", []), dtype=np.float32).reshape(-1, 2)
        if corners.shape[0] != 4:
            return False, np.zeros((3,), dtype=np.float64), "invalid_corners"

        image_width = float(getattr(obs, "image_width", 0.0) or self.image_width_fallback)
        image_height = float(getattr(obs, "image_height", 0.0) or image_width * 0.75)
        k = self._camera_matrix(image_width, image_height)
        dist = self._dist_coeffs()

        s = float(self.marker_size_m)
        obj = np.array(
            [
                [-s / 2.0, s / 2.0, 0.0],
                [s / 2.0, s / 2.0, 0.0],
                [s / 2.0, -s / 2.0, 0.0],
                [-s / 2.0, -s / 2.0, 0.0],
            ],
            dtype=np.float32,
        )

        flags = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
        try:
            ok, _rvec, tvec = cv2.solvePnP(obj, corners, k, dist, flags=flags)
        except Exception as exc:
            return False, np.zeros((3,), dtype=np.float64), f"solvePnP_error:{exc}"
        if not ok:
            return False, np.zeros((3,), dtype=np.float64), "solvePnP_failed"
        t = np.asarray(tvec, dtype=np.float64).reshape(3)
        dist_m = float(np.linalg.norm(t))
        if not (self.min_valid_distance_m <= dist_m <= self.max_valid_distance_m):
            return False, t, f"distance_out_of_range:{dist_m:.2f}"
        return True, t, "pnp_ok"

    def _camera_tvec_to_body_forward_left(self, tvec: np.ndarray) -> Tuple[float, float, float, float]:
        """Convert OpenCV camera tvec to robot body forward/left/up.

        OpenCV camera convention is approximately:
          +X right, +Y down, +Z forward.
        Robot/body 2D convention used here is:
          +forward along robot heading, +left perpendicular to heading.
        Default mapping for a front camera:
          body_forward = camera_z, body_left = -camera_x, body_up = -camera_y.
        """
        x_cam, y_cam, z_cam = float(tvec[0]), float(tvec[1]), float(tvec[2])
        v_body = np.array([z_cam, -x_cam, -y_cam], dtype=np.float64)
        roll, pitch, yaw = self.camera_rotation_rpy_deg
        rot = self._rpy_matrix(roll, pitch, yaw)
        v_body = rot @ v_body
        tx, ty, tz = self.camera_translation_body_m
        v_body = v_body + np.array([tx, ty, tz], dtype=np.float64)
        forward_m = float(v_body[0])
        left_m = float(v_body[1])
        up_m = float(v_body[2])
        dist_m = float(np.linalg.norm(tvec))
        return forward_m, left_m, up_m, dist_m

    def _body_forward_left_to_world(self, pose, forward_m: float, left_m: float) -> Tuple[float, float]:
        yaw = float(pose.yaw)
        hx, hy = math.cos(yaw), math.sin(yaw)
        lx, ly = -math.sin(yaw), math.cos(yaw)
        wx = float(pose.x) + forward_m * hx + left_m * lx
        wy = float(pose.y) + forward_m * hy + left_m * ly
        return wx, wy

    def _predefined_map_node_candidates(self, planner) -> List[Tuple[str, float, float]]:
        """Return known/predefined map nodes for snapping predictions.

        Actual ArUco markers are placed on grid nodes, so pose-based estimates
        should be projected to one of those nodes instead of keeping arbitrary
        floating-point coordinates.  Prefer the full rectangular grid from
        world.yaml; also include entry points and already registered topology
        nodes for robustness.
        """
        topo = getattr(planner, "map", None)
        if topo is None:
            return []

        out: List[Tuple[str, float, float]] = []
        seen = set()

        def add_node(key: str, x: float, y: float) -> None:
            if not key or key in seen:
                return
            seen.add(key)
            out.append((key, float(x), float(y)))

        grid_xs = list(getattr(topo, "grid_xs", []) or [])
        grid_ys = list(getattr(topo, "grid_ys", []) or [])
        if grid_xs and grid_ys and hasattr(topo, "key_from_xy"):
            for gx in grid_xs:
                for gy in grid_ys:
                    try:
                        key = topo.key_from_xy(float(gx), float(gy))
                    except Exception:
                        key = f"N:{float(gx):.2f},{float(gy):.2f}"
                    add_node(key, float(gx), float(gy))

        for ex, ey in list(getattr(topo, "entry_points", []) or []):
            try:
                key = topo.key_from_xy(float(ex), float(ey))
            except Exception:
                key = f"N:{float(ex):.2f},{float(ey):.2f}"
            add_node(key, float(ex), float(ey))

        for key, node in getattr(topo, "nodes", {}).items():
            add_node(str(key), float(node.x), float(node.y))

        return out

    def _nearest_predefined_map_node_key(self, world_x: float, world_y: float, planner) -> Tuple[str, float, float]:
        candidates = self._predefined_map_node_candidates(planner)
        if not candidates:
            topo = getattr(planner, "map", None)
            if topo is not None and hasattr(topo, "key_from_xy"):
                try:
                    key = topo.key_from_xy(float(world_x), float(world_y))
                    xy = self._parse_node_key_xy(key)
                    if xy is not None:
                        return key, xy[0], xy[1]
                    return key, float(world_x), float(world_y)
                except Exception:
                    pass
            return f"N:{world_x:.2f},{world_y:.2f}", float(world_x), float(world_y)

        key, x, y = min(
            candidates,
            key=lambda item: (float(item[1]) - float(world_x)) ** 2 + (float(item[2]) - float(world_y)) ** 2,
        )
        return key, x, y

    def _candidate_nodes_from_world_xy(self, world_x: float, world_y: float, planner) -> List[str]:
        topo = getattr(planner, "map", None)
        if topo is None:
            return [f"N:{world_x:.2f},{world_y:.2f}"]

        if self.snap_pose_prediction_to_map_node:
            center_key, cx, cy = self._nearest_predefined_map_node_key(world_x, world_y, planner)
        else:
            try:
                center_key = topo.key_from_xy(float(world_x), float(world_y))
            except Exception:
                center_key = f"N:{world_x:.2f},{world_y:.2f}"
            xy = self._parse_node_key_xy(center_key)
            cx, cy = xy if xy is not None else (float(world_x), float(world_y))

        keys: List[str] = [center_key]

        radius = max(0, int(self.candidate_neighbor_radius))
        if radius <= 0:
            return keys

        dx = float(getattr(topo, "grid_dx", 1.0))
        dy = float(getattr(topo, "grid_dy", 1.0))
        neighbor_candidates: List[Tuple[float, str]] = []
        for ix in range(-radius, radius + 1):
            for iy in range(-radius, radius + 1):
                if ix == 0 and iy == 0:
                    continue
                x = cx + ix * dx
                y = cy + iy * dy
                if hasattr(topo, "xy_is_outside_grid") and topo.xy_is_outside_grid(
                    x,
                    y,
                    margin=float(getattr(topo, "grid_snap_tolerance_m", 0.35)) * 0.2,
                ):
                    continue
                if self.snap_pose_prediction_to_map_node:
                    key, sx, sy = self._nearest_predefined_map_node_key(x, y, planner)
                    d2 = (sx - float(world_x)) ** 2 + (sy - float(world_y)) ** 2
                else:
                    try:
                        key = topo.key_from_xy(x, y)
                    except Exception:
                        key = f"N:{x:.2f},{y:.2f}"
                    d2 = (x - float(world_x)) ** 2 + (y - float(world_y)) ** 2
                if key not in keys:
                    neighbor_candidates.append((d2, key))

        for _d2, key in sorted(neighbor_candidates, key=lambda item: item[0]):
            if key not in keys:
                keys.append(key)
        return keys

    def _pose_based_prediction(self, obs, pose, planner) -> Dict:
        """Return pose-based prediction metadata for one observation."""
        ok, tvec, reason = self._solve_marker_tvec(obs)
        if not ok:
            return {
                "ok": False,
                "method": f"pnp_failed:{reason}",
                "candidate_node_keys": [],
                "best_node_key": "",
                "distance_m": 0.0,
                "forward_m": 0.0,
                "lateral_m": 0.0,
                "world_x": 0.0,
                "world_y": 0.0,
            }

        forward_m, left_m, _up_m, dist_m = self._camera_tvec_to_body_forward_left(tvec)
        wx, wy = self._body_forward_left_to_world(pose, forward_m, left_m)
        candidates = self._candidate_nodes_from_world_xy(wx, wy, planner)
        return {
            "ok": True,
            "method": "pnp_node_centered",
            "candidate_node_keys": candidates,
            "best_node_key": candidates[0] if candidates else "",
            "distance_m": dist_m,
            "forward_m": forward_m,
            "lateral_m": left_m,
            "world_x": wx,
            "world_y": wy,
        }

    # ------------------------------------------------------------------
    # Track / commit logic
    # ------------------------------------------------------------------
    def _make_updated_cue(
        self,
        old: Optional[FrontArucoCue],
        *,
        marker_id: int,
        relative_dir: str,
        sector: str,
        global_dir: str,
        center_x: float,
        center_y: float,
        x_norm: float,
        area_px: float,
        frame_idx: int,
        already_found: bool,
        candidate_node_keys: Sequence[str],
        prediction_method: str = "preview",
        estimated_distance_m: float = 0.0,
        estimated_forward_m: float = 0.0,
        estimated_lateral_m: float = 0.0,
        estimated_world_x: float = 0.0,
        estimated_world_y: float = 0.0,
        pnp_success: bool = False,
    ) -> FrontArucoCue:
        if old is None:
            stable_count = 1
            first_seen = frame_idx
        else:
            stable_count = old.stable_count + 1 if old.relative_dir == relative_dir else 1
            first_seen = old.first_seen_frame

        active = stable_count >= self.stable_frames and not (self.prefer_unseen_only and already_found)
        score = self._score(area_px, x_norm, relative_dir, stable_count, already_found)
        candidates = list(candidate_node_keys)
        return FrontArucoCue(
            marker_id=int(marker_id),
            relative_dir=relative_dir,
            sector=sector,
            global_dir=global_dir,
            center_x=float(center_x),
            center_y=float(center_y),
            x_norm=float(x_norm),
            area_px=float(area_px),
            score=score,
            stable_count=int(stable_count),
            first_seen_frame=int(first_seen),
            last_seen_frame=int(frame_idx),
            active=bool(active),
            candidate_node_keys=candidates,
            best_node_key=candidates[0] if candidates else "",
            already_found=bool(already_found),
            prediction_method=str(prediction_method),
            estimated_distance_m=float(estimated_distance_m),
            estimated_forward_m=float(estimated_forward_m),
            estimated_lateral_m=float(estimated_lateral_m),
            estimated_world_x=float(estimated_world_x),
            estimated_world_y=float(estimated_world_y),
            pnp_success=bool(pnp_success),
        )

    def _observation_to_cue(
        self,
        marker_id: int,
        obs,
        pose,
        planner,
        frame_idx: int,
        already_found: bool,
        *,
        use_pose_prediction: bool = False,
        node_key: str = "",
    ) -> FrontArucoCue:
        center = getattr(obs, "center", (0.0, 0.0))
        cx = float(center[0])
        cy = float(center[1])
        image_width = float(getattr(obs, "image_width", 0.0) or self.image_width_fallback)
        x_norm = max(0.0, min(1.0, cx / max(image_width, 1.0)))
        relative_dir = self._relative_dir_from_x(x_norm)
        sector = self._sector_from_relative_dir(relative_dir)
        global_dir = self._global_prediction_dir(float(pose.yaw), relative_dir)

        candidates: List[str] = []
        pred = None
        if use_pose_prediction:
            pred = self._pose_based_prediction(obs, pose, planner)
            if pred.get("ok", False):
                candidates = list(pred.get("candidate_node_keys", []) or [])
                global_dir = "POSE"
            elif self.fallback_to_heuristic:
                candidates = self._candidate_nodes_heuristic(pose, planner, global_dir, node_key=node_key)
            else:
                candidates = []
        else:
            candidates = self._candidate_nodes_heuristic(pose, planner, global_dir, node_key=node_key)

        old = self._tracks.get(marker_id)
        cue = self._make_updated_cue(
            old,
            marker_id=marker_id,
            relative_dir=relative_dir,
            sector=sector,
            global_dir=global_dir,
            center_x=cx,
            center_y=cy,
            x_norm=x_norm,
            area_px=float(getattr(obs, "area_px", 0.0)),
            frame_idx=frame_idx,
            already_found=already_found,
            candidate_node_keys=candidates,
            prediction_method=str(pred.get("method", "preview") if pred else "preview"),
            estimated_distance_m=float(pred.get("distance_m", 0.0) if pred else 0.0),
            estimated_forward_m=float(pred.get("forward_m", 0.0) if pred else 0.0),
            estimated_lateral_m=float(pred.get("lateral_m", 0.0) if pred else 0.0),
            estimated_world_x=float(pred.get("world_x", 0.0) if pred else 0.0),
            estimated_world_y=float(pred.get("world_y", 0.0) if pred else 0.0),
            pnp_success=bool(pred.get("ok", False) if pred else False),
        )
        return cue

    def _update_prediction_record(self, cue: FrontArucoCue, source_node_key: str = "") -> None:
        """Persist or update the predicted map record for a node-centered cue."""
        if not self.persist_predictions:
            return
        old = self.predicted_records.get(cue.marker_id)
        if old is None:
            first = cue.last_seen_frame
            seen_count = 1
        else:
            first = old.first_pred_frame
            seen_count = old.seen_count + 1

        # Pose-based confidence favors stable detections and short distances.
        if cue.pnp_success:
            dist_term = 1.0 - min(1.0, cue.estimated_distance_m / max(self.pose_confidence_distance_m, 1e-6))
            stable_term = min(1.0, cue.stable_count / max(self.stable_frames, 1))
            confidence = max(0.0, min(1.0, 0.55 * stable_term + 0.45 * dist_term))
        else:
            confidence = max(0.0, min(1.0, cue.score / 4.0))

        self.predicted_records[cue.marker_id] = PredictedMarkerRecord(
            marker_id=cue.marker_id,
            relative_dir=cue.relative_dir,
            sector=cue.sector,
            global_dir=cue.global_dir,
            candidate_node_keys=list(cue.candidate_node_keys),
            best_node_key=cue.best_node_key,
            score=cue.score,
            confidence=confidence,
            first_pred_frame=int(first),
            last_seen_frame=int(cue.last_seen_frame),
            seen_count=int(seen_count),
            stable_count=int(cue.stable_count),
            already_found=bool(cue.already_found),
            active_now=bool(cue.active),
            last_x_norm=float(cue.x_norm),
            last_area_px=float(cue.area_px),
            prediction_method=str(cue.prediction_method),
            estimated_distance_m=float(cue.estimated_distance_m),
            estimated_forward_m=float(cue.estimated_forward_m),
            estimated_lateral_m=float(cue.estimated_lateral_m),
            estimated_world_x=float(cue.estimated_world_x),
            estimated_world_y=float(cue.estimated_world_y),
            source_node_key=str(source_node_key),
            pnp_success=bool(cue.pnp_success),
        )
        self._prune_persistent_records()

    def _prune_persistent_records(self) -> None:
        if self.max_persistent_records <= 0:
            return
        if len(self.predicted_records) <= self.max_persistent_records:
            return
        items = sorted(self.predicted_records.items(), key=lambda kv: kv[1].last_seen_frame)
        for marker_id, _rec in items[: len(items) - self.max_persistent_records]:
            self.predicted_records.pop(marker_id, None)

    def _mark_confirmed_predictions(self, found_ids: Set[int]) -> None:
        for marker_id in list(self.predicted_records.keys()):
            rec = self.predicted_records[marker_id]
            if marker_id in found_ids:
                if self.keep_confirmed_predictions:
                    rec.already_found = True
                    rec.active_now = False
                else:
                    self.predicted_records.pop(marker_id, None)

    def _largest_observation_by_id(self, result) -> Dict[int, object]:
        observations = list(getattr(result, "observations", []) or []) if result is not None else []
        by_id: Dict[int, object] = {}
        for obs in observations:
            mid = int(getattr(obs, "marker_id", -1))
            if mid < 0:
                continue
            prev = by_id.get(mid)
            if prev is None or float(getattr(obs, "area_px", 0.0)) > float(getattr(prev, "area_px", 0.0)):
                by_id[mid] = obs
        return by_id

    def update(
        self,
        result,
        pose,
        planner,
        frame_idx: int,
        already_found_ids: Iterable[int] | None = None,
        active: bool = True,
    ) -> "FrontArucoCueManager":
        """Update front-camera tracks and, by default, real-time predictions.

        In Step 3.6, persistent predictions are updated every frame from the
        front camera.  The predicted world position is snapped to the nearest
        predefined map/grid node because actual ArUco markers are located on
        nodes.  If ``front_pose_estimation.prediction_only_when_node_centered``
        is set true, this method falls back to preview-only behavior and runtime
        may call ``commit_node_predictions()`` at CENTER_NODE.
        """
        self.last_update_frame = int(frame_idx)
        found_ids: Set[int] = {int(v) for v in (already_found_ids or set())}
        self._mark_confirmed_predictions(found_ids)

        if not self.enabled:
            self.reset("disabled", clear_predictions=False)
            return self
        if not active:
            self.reset("inactive_after_marker_phase", clear_predictions=False)
            return self

        by_id = self._largest_observation_by_id(result)
        seen_this_frame: Set[int] = set()
        self.last_reason = "ok" if by_id else (getattr(result, "reason", "no_front_detection") if result is not None else "no_front_detection")

        for marker_id, obs in by_id.items():
            already_found = marker_id in found_ids
            use_pose_prediction = bool(self.pose_enabled and not self.node_only_prediction)
            cue = self._observation_to_cue(
                marker_id,
                obs,
                pose,
                planner,
                frame_idx,
                already_found,
                use_pose_prediction=use_pose_prediction,
            )
            self._tracks[marker_id] = cue
            seen_this_frame.add(marker_id)

            if not self.node_only_prediction and not (self.prefer_unseen_only and already_found):
                self._update_prediction_record(cue, source_node_key="realtime")
                self.last_commit_frame = int(frame_idx)

        if not self.node_only_prediction and by_id:
            self.last_commit_reason = f"realtime_updated={len(by_id)}"

        stale_ids = []
        for marker_id, cue in self._tracks.items():
            if marker_id in seen_this_frame:
                continue
            if int(frame_idx) - int(cue.last_seen_frame) > self.stale_frames:
                stale_ids.append(marker_id)
        for marker_id in stale_ids:
            self._tracks.pop(marker_id, None)

        self.active_cues = sorted(
            [cue for cue in self._tracks.values() if cue.active],
            key=lambda c: c.score,
            reverse=True,
        )
        self.best_cue = self.active_cues[0] if self.active_cues else None

        # Persistent records should no longer be marked active_now after their
        # short-lived track expires.
        active_ids = {cue.marker_id for cue in self.active_cues}
        for marker_id, rec in self.predicted_records.items():
            rec.active_now = marker_id in active_ids and not rec.already_found
        return self

    def commit_node_predictions(
        self,
        result,
        pose,
        planner,
        frame_idx: int,
        node_key: str,
        already_found_ids: Iterable[int] | None = None,
    ) -> List[PredictedMarkerRecord]:
        """Commit pose-based predictions at a confirmed node.

        This method is kept for optional node-only mode.  In the default
        real-time mode, ``update()`` already writes to ``predicted_records`` and
        runtime does not need to call this method.
        """
        self.last_commit_frame = int(frame_idx)
        found_ids: Set[int] = {int(v) for v in (already_found_ids or set())}
        self._mark_confirmed_predictions(found_ids)

        if not self.enabled:
            self.last_commit_reason = "disabled"
            return []
        if result is None or not getattr(result, "observations", None):
            self.last_commit_reason = "no_front_marker_at_node"
            return []

        by_id = self._largest_observation_by_id(result)
        committed: List[PredictedMarkerRecord] = []
        for marker_id, obs in by_id.items():
            already_found = marker_id in found_ids
            if self.prefer_unseen_only and already_found:
                continue

            cue = self._observation_to_cue(
                marker_id,
                obs,
                pose,
                planner,
                frame_idx,
                already_found,
                use_pose_prediction=True,
                node_key=node_key,
            )
            # A node-centered commit is already a stable event.  Still preserve
            # stable_count from the preview track if it exists.
            cue.active = not (self.prefer_unseen_only and already_found)
            self._tracks[marker_id] = cue
            self._update_prediction_record(cue, source_node_key=node_key)
            rec = self.predicted_records.get(marker_id)
            if rec is not None:
                committed.append(rec)

        self.active_cues = sorted(
            [cue for cue in self._tracks.values() if cue.active],
            key=lambda c: c.score,
            reverse=True,
        )
        self.best_cue = self.active_cues[0] if self.active_cues else None
        self.last_commit_reason = f"committed={len(committed)}@{node_key}"
        return committed

    def cues_by_direction(self) -> Dict[str, List[FrontArucoCue]]:
        out = {"left": [], "front": [], "right": []}
        for cue in self.active_cues:
            out.setdefault(cue.relative_dir, []).append(cue)
        return out

    def all_tracks(self) -> List[FrontArucoCue]:
        return sorted(self._tracks.values(), key=lambda c: c.score, reverse=True)

    def prediction_records(self, include_confirmed: bool = True) -> List[PredictedMarkerRecord]:
        records = list(self.predicted_records.values())
        if not include_confirmed:
            records = [r for r in records if not r.already_found]
        return sorted(records, key=lambda r: (r.already_found, -r.confidence, -r.score, r.marker_id))

    def status_text(self) -> str:
        if not self.enabled:
            return "front_cue: disabled"
        prediction_count = len(self.predicted_records)
        if self.best_cue is None:
            track_count = len(self._tracks)
            if track_count:
                return (
                    f"front_cue: realtime tracks={track_count} predictions={prediction_count} "
                    f"last_commit={self.last_commit_reason}"
                )
            return (
                f"front_cue: none predictions={prediction_count} "
                f"reason={self.last_reason} last_commit={self.last_commit_reason}"
            )
        c = self.best_cue
        method = getattr(c, "prediction_method", "preview")
        dist = getattr(c, "estimated_distance_m", 0.0)
        dist_txt = f" dist={dist:.2f}m" if dist > 0.0 else ""
        return (
            f"front_cue: BEST id={c.marker_id} {c.sector}/{c.global_dir} "
            f"stable={c.stable_count} score={c.score:.2f}{dist_txt} "
            f"node={c.best_node_key or '?'} method={method} predictions={prediction_count}"
        )
