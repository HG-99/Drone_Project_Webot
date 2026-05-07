"""Configuration loading utilities for the line tracker controller."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml
except ImportError as exc:  # pragma: no cover - depends on Webots Python env
    raise ImportError(
        "PyYAML is required. Install it in the Python environment used by Webots: "
        "pip install pyyaml"
    ) from exc


DEFAULT_CONFIG: Dict[str, Any] = {
    "camera": {
        "down_camera_name": "down_camera",
        "front_camera_enabled": True,
        "front_camera_name": "front_camera",
        # Backward-compatible default used by the down camera.
        "image_rotation": "none",  # none | rot90_cw | rot90_ccw | rot180
        # Optional independent rotation for the front camera.
        "front_image_rotation": "none",
        "forward_dir_in_image": "up",  # up | down | left | right
    },
    "line_detection": {
        "black_threshold": 80,
        "min_mask_area": 300,
        "roi_y_min_ratio": 0.12,
        "roi_y_max_ratio": 0.88,
        "roi_x_min_ratio": 0.18,
        "roi_x_max_ratio": 0.82,
        "morph_kernel_size": 5,
    },
    "node_detection": {
        "enabled": True,
        # Use a wide ROI because T/cross/corner branches can be outside the
        # narrow line-following ROI.
        "roi_y_min_ratio": 0.02,
        "roi_y_max_ratio": 0.98,
        "roi_x_min_ratio": 0.02,
        "roi_x_max_ratio": 0.98,
        "min_area": 3500,
        "projection_threshold_ratio": 0.45,
        # A vertical axis must create a strong column peak and a horizontal axis
        # must create a strong row peak.  This prevents a plain straight line
        # from being treated as a node.
        "min_axis_peak_ratio": 0.16,
        # Arm classification around the geometric center.
        "arm_band_ratio": 0.075,
        "min_arm_length_ratio": 0.10,
        "min_row_col_occupancy": 0.18,
        "center_gap_px": 6,
        "dead_end_as_node": False,
        "require_longitudinal_arm": True,
        # Centering controller. Positive forward_error means move forward.
        "kp_forward": 0.35,
        "max_forward_speed_mps": 0.16,
        "kp_yaw": 1.0,
        "max_yaw_rate": 0.45,
        "yaw_sign": None,  # None => use control.yaw_sign
        "center_lateral_tolerance": 0.055,
        "center_forward_tolerance": 0.055,
        "hold_center_frames": 6,
        "stop_when_centered": True,
    },
    # Kept for backward compatibility with older YAML files.  If a user still
    # has `intersection:` in YAML, load_config() maps it into node_detection.
    "intersection": {},
    "planner": {
        "enabled": True,
        "mode": "true_dfs_stack",
        "use_true_dfs_stack": True,
        "decision_priority": ["front", "left", "right", "back"],
        "allow_backtracking": True,
        "allow_known_edge_reuse": False,
        "mark_attempted_edges": True,
        "node_rearm_distance_m": 0.65,
        "turn_kp_yaw": 2.2,
        "turn_max_yaw_rate": 0.85,
        "turn_yaw_tolerance_rad": 0.04,
        "leave_speed_mps": 0.18,
        "leave_distance_m": 0.45,
        "leave_snap_to_node_center": True,
        "avoid_outside_edges": True,
        "allow_outside_edges": False,
        "prefer_inward_from_boundary": True,
        "avoid_revisited_nodes": True,
        "avoid_entry_node_reentry": True,
    },
    "map": {
        "enabled": True,
        "world_config_path": "project/config/world.yaml",
        "save_path": "project/debug_frames/topology_map.json",
        "node_merge_distance_m": 0.35,
        "grid_snap_tolerance_m": 0.35,
        "coord_round_decimals": 2,
        "default_grid_dx_m": 1.0,
        "default_grid_dy_m": 1.0,
    },
    "control": {
        "forward_speed_mps": 0.25,
        "kp_yaw": 1.2,
        "max_yaw_rate": 0.6,
        "yaw_sign": -1.0,
        "fixed_z": 1.0,
    },
    "lost_line": {
        "stop_when_lost": True,
        "search_when_lost": False,
        "search_yaw_rate": 0.25,
    },
    "recovery": {
        "backtrack_on_line_lost": True,
        "backtrack_speed_mps": 0.20,
        "backtrack_max_yaw_rate": 1.2,
        "backtrack_position_tolerance_m": 0.035,
        "backtrack_yaw_tolerance_rad": 0.05,
    },
    "return_home": {
        "enabled": True,
        "target": "entry_start",  # entry_start | initial_pose
        "speed_mps": 0.20,
        "max_yaw_rate": 1.2,
        "position_tolerance_m": 0.035,
        "yaw_tolerance_rad": 0.05,
    },

    "aruco": {
        "enabled": True,
        "dictionary": "DICT_4X4_50",
        # None means: read marker.count from map.world_config_path.
        "expected_count": None,
        "min_area_px": 400.0,
        "trigger_revisit_when_all_found": True,
        "draw_debug": True,
    },
    "front_aruco": {
        # Step 2/3 scope:
        # - run ArUco detection on the front camera for visualization/cue generation
        # - do NOT update ArucoMarkerMemory from front-camera detections
        # - do NOT bias the DFS planner yet
        "enabled": True,
        "dictionary": "DICT_4X4_50",
        "min_area_px": 120.0,
        "draw_debug": True,
    },
    "front_cue": {
        # Step 3.6 scope:
        # - keep preview tracks from front-camera ArUco detections;
        # - update persistent predicted-marker records in real time;
        # - snap pose-based estimates to predefined map/grid nodes because
        #   actual ArUco markers are located on nodes;
        # - do NOT change DFS direction priority yet.
        "enabled": True,
        "stable_frames": 3,
        "stale_frames": 15,
        "center_deadband_ratio": 0.20,
        "prefer_unseen_only": True,
        "max_prediction_steps": 3,
        "persist_predictions": True,
        "keep_confirmed_predictions": True,
        "max_persistent_records": 50,
        "area_score_scale": 400.0,
        "area_weight": 1.0,
        "center_weight": 0.7,
        "stable_weight": 0.6,
        "unseen_bonus": 2.0,
        "seen_penalty": -3.0,
        "image_width_fallback": 640.0,
    },
    "front_pose_estimation": {
        # Pose-based ArUco Marker Prediction.  Default is real-time update,
        # with every predicted world coordinate snapped to a predefined map node.
        # If fx/fy/cx/cy are 0, the controller approximates intrinsics from FOV.
        "enabled": True,
        "prediction_only_when_node_centered": False,
        "snap_pose_prediction_to_map_node": True,
        # Detected ArUco code square side length. For the generated marker
        # texture: outer_size_m=0.50, marker_code_size_px=824, canvas_size_px=1024
        # => 0.4023 m.
        "marker_size_m": 0.4023,
        "camera_matrix": {
            "fx": 0.0,
            "fy": 0.0,
            "cx": 0.0,
            "cy": 0.0,
        },
        # Webots camera.fieldOfView = 1.2 rad = 68.75 deg.
        "fov_x_deg": 68.75,
        "fov_y_deg": 0.0,
        "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        "camera_to_body": {
            # [forward, left, up] camera origin offset from robot center.
            "translation_m": [0.20, 0.0, 0.02],
            # Optional residual rotation applied after the default OpenCV
            # camera -> robot body mapping. pitch=+45 means front-down camera.
            "rotation_rpy_deg": [0.0, 30.0, 0.0],
        },
        "min_valid_distance_m": 0.05,
        "max_valid_distance_m": 8.0,
        "confidence_distance_m": 5.0,
        "candidate_neighbor_radius": 0,
        "fallback_to_heuristic": True,
    },
    "marker_hunt": {
        # Step 4 exploration assistance before every ArUco marker is confirmed.
        # Front-camera predicted marker nodes are used as A* targets on the
        # predefined grid.  If no safe predicted target exists, runtime uses
        # observation-aware Phase-1 grid search instead of DFS.
        "enabled": True,
        "start_with_any_prediction": True,
        "global_hunt_when_known_count_reaches_expected": True,
        "prioritize_active_predictions": True,
        "lock_target_until_reached": True,
        "allow_target_replan": True,
        "ignore_current_node_as_target": True,
        "require_next_dir_active": True,
        "fallback_to_dfs": False,
        "reject_unconfirmed_on_arrival": True,
        "prefer_straight_targets": True,
        "min_prediction_confidence": 0.15,
        "min_prediction_score": 0.0,
    },
    "node_scan": {
        # Selective scan at centered nodes before choosing the next route.
        # Instead of blindly rotating 360 degrees at every node, scan only
        # useful visible exits and skip directions that are already known,
        # already traversed, failed, outside the grid, or point back to entry.
        "enabled": True,
        "directions": ["N", "E", "S", "W"],
        "hold_frames_per_direction": 6,
        "once_per_node": True,
        "only_before_all_markers_found": True,
        "skip_when_revisit_started": True,
        "scan_at_entry_node": True,
        "scan_only_active_node_dirs": True,
        "skip_known_neighbor_nodes": True,
        "skip_visited_edges": True,
        "skip_failed_edges": True,
        "skip_outside_grid_dirs": True,
        "skip_entry_node_neighbor": True,
        "scan_current_heading_first": True,
        # Observation-aware negative map.
        "mark_negative_from_scan": True,
        "skip_observed_negative_nodes": True,
        "negative_visibility_steps": 3,
        # Side width around the forward scan ray to mark as checked-negative.
        # 0: center ray only, 1: include one adjacent grid column/row per side.
        # By default this width is used only after the robot rotates left/right
        # from the node-entry heading, so the initial straight look does not
        # incorrectly mark diagonal nodes as no-ArUco.
        "negative_visibility_side_width_steps": 0,
        "negative_side_width_only_when_rotated": True,
        "negative_side_width_turn_mode": "orthogonal_only",
        "clear_negative_when_predicted": True,
        "skip_current_negative_node": True,
    },
    "node_pass_through": {
        # Do not stop at every decision node during Phase 1.  If a node is
        # already marked no-ArUco in the Predicted/Negative Marker Node Map and
        # the current A* route continues straight through it, pass through
        # without CENTER_NODE / SCAN_NODE.  Stop is still forced for route
        # targets, turns, positive predictions, and confirmed marker nodes.
        "enabled": True,
        "only_before_all_markers_found": True,
        "skip_negative_nodes_only": True,
        "target_nodes_must_stop": True,
        "positive_nodes_must_stop": True,
        "confirmed_marker_nodes_must_stop": True,
        "require_grid_path": True,
        "require_straight_route": True,
        "require_front_arm": True,
        "require_same_heading": True,
        "record_pass_through_nodes": True,
    },
    "phase1_search": {
        # DFS fallback replacement before all ArUco markers are confirmed.
        # The search target is the nearest unvisited grid node that is not marked
        # no-ArUco in the Predicted/Negative Marker Node Map.  If the local
        # neighborhood is fully negative/visited, escape routing may pass
        # through those nodes only to reach an unvisited non-negative node.
        "enabled": True,
        "avoid_negative_goals": True,
        "avoid_visited_goals": True,
        "avoid_negative_pass_through": True,
        "avoid_visited_pass_through": True,
        "allow_escape_pass_through": True,
        "require_next_dir_active": True,
        "prefer_unobserved_targets": True,
        "include_entry_node_as_target": False,
        # Information-gain target scoring. Lower score is better:
        # distance + turns + pass-through penalties - unknown/positive bonuses.
        "use_information_gain_scoring": True,
        "distance_cost_weight": 1.0,
        "turn_count_penalty": 0.15,
        "unknown_neighbor_bonus": 0.80,
        "positive_prediction_bonus": 4.0,
        "observed_target_penalty": 0.30,
        "negative_pass_through_penalty": 2.0,
        "visited_pass_through_penalty": 0.60,
        "info_gain_neighbor_radius": 1,
        "info_gain_include_target": True,
    },
    "marker_revisit": {
        "enabled": True,
        "unique_nodes_only": True,
        "skip_duplicate_target_nodes": False,
    },
    "marker_return": {
        # Phase 2 planner used after every ArUco marker has been found.
        # This planner does not reuse DFS stack order or visited topology edges.
        "enabled": True,
        "planner": "predefined_grid_shortest_path",
        "use_predefined_grid": True,
        "use_visited_topology_edges": False,
        "ordinary_nodes_reusable": True,
        "forbid_all_non_target_marker_nodes": True,
        "route_to_entry_after_markers": True,
        "direction_priority": ["E", "N", "W", "S"],
        # Step 5 route smoothing: reduce zigzag by preferring long straight
        # grid segments among equal-distance Manhattan routes.
        "prefer_straight_paths": True,
        "turn_penalty_cost": 0.80,
    },
    "debug": {
        "enabled": True,
        "window_scale": 0.7,
        "show_mask": True,
        "save_frames": False,
        "save_dir": "project/debug_frames",
        "pseudo_odometry_map": {
            "enabled": True,
            "panel_size_px": 720,
            "padding_px": 36,
            "path_sample_distance_m": 0.08,
            "sample_node_radius_px": 2,
            "show_node_labels": True,
            "max_node_labels": 30,
            "save_panel": False,
            "save_panel_name": "pseudo_odometry_map_latest.png",
        },
        "marker_node_map": {
            "enabled": True,
            "draw_reverse_edges": True,
            "show_labels": True,
            "save_panel": False,
            "save_panel_name": "aruco_marker_node_map_latest.png",
        },
        "predicted_marker_node_map": {
            "enabled": True,
            "draw_candidate_rays": True,
            "show_labels": True,
            "save_panel": False,
            "save_panel_name": "predicted_aruco_marker_node_map_latest.png",
        },
    },
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into base and return a new dictionary."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def find_project_root(start: Optional[Path] = None) -> Path:
    """Find the `project` directory from this file or current working directory."""
    if start is None:
        start = Path(__file__).resolve()

    candidates = [start] + list(start.parents)
    for path in candidates:
        p = path if path.is_dir() else path.parent
        if (p / "config").is_dir() and (p / "controllers").is_dir():
            return p

    cwd = Path.cwd().resolve()
    for path in [cwd] + list(cwd.parents):
        if (path / "config").is_dir() and (path / "controllers").is_dir():
            return path

    return cwd


def default_config_path() -> Path:
    return find_project_root() / "config" / "line_tracker.yaml"


def _normalize_legacy_sections(cfg: Dict[str, Any], user_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Map old `intersection:` settings into `node_detection:` if needed."""
    if user_cfg and "intersection" in user_cfg:
        # Old config files used intersection.  New code uses node_detection.
        # Values explicitly placed in node_detection take priority.
        legacy = cfg.get("intersection", {}) or {}
        current = cfg.get("node_detection", {}) or {}
        cfg["node_detection"] = deep_merge(current, legacy)
    return cfg


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML config and merge it with DEFAULT_CONFIG."""
    path = Path(config_path).expanduser() if config_path else default_config_path()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()

    user_cfg = {}
    if not path.exists():
        print(f"[WARN] Config not found: {path}")
        print("[WARN] Falling back to built-in DEFAULT_CONFIG.")
        cfg = copy.deepcopy(DEFAULT_CONFIG)
    else:
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        cfg = deep_merge(DEFAULT_CONFIG, user_cfg)
        cfg = _normalize_legacy_sections(cfg, user_cfg)

    cfg["_meta"] = {
        "config_path": str(path),
        "project_root": str(find_project_root()),
    }
    validate_config(cfg)
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    """Validate the minimum fields used by the controller."""
    cam = cfg["camera"]
    valid_rotations = {"none", "rot90_cw", "rot90_ccw", "rot180"}
    if cam["image_rotation"] not in valid_rotations:
        raise ValueError(f"Invalid image_rotation: {cam['image_rotation']}")
    if cam.get("front_image_rotation", "none") not in valid_rotations:
        raise ValueError(f"Invalid front_image_rotation: {cam.get('front_image_rotation')}")
    if cam["forward_dir_in_image"] not in {"up", "down", "left", "right"}:
        raise ValueError(f"Invalid forward_dir_in_image: {cam['forward_dir_in_image']}")

    for section_name in ["line_detection", "node_detection"]:
        sec = cfg.get(section_name, {})
        for key in ["roi_y_min_ratio", "roi_y_max_ratio", "roi_x_min_ratio", "roi_x_max_ratio"]:
            if key not in sec:
                continue
            v = float(sec[key])
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{section_name}.{key} must be in [0, 1], got {v}")
        if sec.get("roi_y_min_ratio", 0.0) >= sec.get("roi_y_max_ratio", 1.0):
            raise ValueError(f"{section_name}: roi_y_min_ratio must be smaller than roi_y_max_ratio")
        if sec.get("roi_x_min_ratio", 0.0) >= sec.get("roi_x_max_ratio", 1.0):
            raise ValueError(f"{section_name}: roi_x_min_ratio must be smaller than roi_x_max_ratio")

    ctrl = cfg["control"]
    if float(ctrl["forward_speed_mps"]) < 0:
        raise ValueError("forward_speed_mps must be non-negative")
    if float(ctrl["max_yaw_rate"]) <= 0:
        raise ValueError("max_yaw_rate must be positive")


def resolve_project_path(path_like: str) -> Path:
    """Resolve paths relative to the project root."""
    p = Path(path_like).expanduser()
    if p.is_absolute():
        return p
    project_root = find_project_root()
    if str(p).startswith("project/"):
        return project_root / p.relative_to("project")
    return project_root / p
