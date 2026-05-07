"""Runtime loop for the rectangular line-tracker Webots controller.

Planner v2 yaw/leave fix:
- follow black line with the down camera
- classify decision nodes: T, cross, ㄱ/ㄴ corners
- center on a node
- record the node/edge in a topological map
- choose next direction using a simple DFS-like planner
- ALWAYS align to the selected GLOBAL yaw before leaving the node
- leave the node along the selected GLOBAL grid direction, not current body yaw
"""

from __future__ import annotations

import argparse
import math
import time
from controller import Supervisor

from .camera_io import enable_camera, read_processed_bgr
from .config_loader import load_config
from .debug_view import DebugView
from .line_detector import detect_line
from .aruco_detector import ArucoMarkerMemory, detect_aruco, draw_aruco_observations
from .front_aruco_cue import FrontArucoCueManager
from .planner import DirectionPlanner, GridRoutePlanner, PlannerDecision
from .robot_motion import (
    KinematicRobotMotion,
    Pose2D,
    clamp,
    compute_motion_command,
    normalize_angle,
    shortest_angle_error,
)
from .map_graph import global_to_yaw, opposite_global_dir


STATE_FOLLOW_LINE = "FOLLOW_LINE"
STATE_CENTER_NODE = "CENTER_NODE"
STATE_SCAN_NODE = "SCAN_NODE"
STATE_TURN_TO_DIRECTION = "TURN_TO_DIRECTION"
STATE_LEAVE_NODE = "LEAVE_NODE"
STATE_STOPPED_NO_PLAN = "STOPPED_NO_PLAN"
STATE_LINE_LOST_STOP = "LINE_LOST_STOP"
STATE_BACKTRACK_TO_LAST_NODE = "BACKTRACK_TO_LAST_NODE"
STATE_RETURN_HOME_TURN = "RETURN_HOME_TURN"
STATE_RETURN_HOME_MOVE = "RETURN_HOME_MOVE"
STATE_RETURN_HOME_DONE = "RETURN_HOME_DONE"
STATE_MARKER_REVISIT_ROUTE = "MARKER_REVISIT_ROUTE"
STATE_MARKER_REVISIT_DONE = "MARKER_REVISIT_DONE"


def parse_args():
    parser = argparse.ArgumentParser(description="Webots line tracker controller with node planner")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to line_tracker.yaml. Default: project/config/line_tracker.yaml",
    )
    return parser.parse_args()


def _node_cfg(cfg):
    return cfg.get("node_detection", cfg.get("intersection", {}))


def compute_node_centering_command(detection, cfg):
    """Return forward speed, yaw rate, centered flag for node centering."""
    node = _node_cfg(cfg)
    ctrl = cfg.get("control", {})

    forward_error = float(detection.node_forward_error)
    lateral_error = float(detection.node_lateral_error)

    forward = float(node.get("kp_forward", 0.35)) * forward_error
    max_forward = float(node.get("max_forward_speed_mps", 0.16))
    forward = clamp(forward, -max_forward, max_forward)

    yaw_sign = node.get("yaw_sign", None)
    if yaw_sign is None:
        yaw_sign = float(ctrl.get("yaw_sign", -1.0))
    yaw_rate = float(yaw_sign) * float(node.get("kp_yaw", 1.0)) * lateral_error
    max_yaw = float(node.get("max_yaw_rate", 0.45))
    yaw_rate = clamp(yaw_rate, -max_yaw, max_yaw)

    lat_tol = float(node.get("center_lateral_tolerance", 0.055))
    fwd_tol = float(node.get("center_forward_tolerance", 0.055))
    centered = abs(lateral_error) <= lat_tol and abs(forward_error) <= fwd_tol

    if centered:
        forward = 0.0
        yaw_rate = 0.0

    return forward, yaw_rate, centered


def compute_turn_command(current_yaw: float, target_yaw: float, cfg):
    planner_cfg = cfg.get("planner", {})
    yaw_err = shortest_angle_error(target_yaw, current_yaw)
    tol = float(planner_cfg.get("turn_yaw_tolerance_rad", 0.04))
    if abs(yaw_err) <= tol:
        return 0.0, True, yaw_err
    yaw_rate = float(planner_cfg.get("turn_kp_yaw", 2.2)) * yaw_err
    max_yaw = float(planner_cfg.get("turn_max_yaw_rate", 0.85))
    yaw_rate = clamp(yaw_rate, -max_yaw, max_yaw)
    return yaw_rate, False, yaw_err


def _get_node_xy(planner: DirectionPlanner, node_key: str, fallback_pose: Pose2D):
    node = planner.map.nodes.get(node_key) if node_key else None
    if node is None:
        return float(fallback_pose.x), float(fallback_pose.y)
    return float(node.x), float(node.y)


def _prepare_leave_start_pose(
    motion: KinematicRobotMotion,
    planner: DirectionPlanner,
    decision: PlannerDecision,
    cfg,
) -> Pose2D:
    """Prepare a clean, grid-aligned pose at the start of LEAVE_NODE.

    This is the key stabilization step.  After node centering, the robot may have
    a small yaw/position bias caused by visual centering.  Before leaving, we
    enforce the selected global yaw and optionally snap x/y to the canonical map
    node coordinate.  Then LEAVE_NODE moves along a global axis.
    """
    pose = motion.get_pose()
    target_yaw = normalize_angle(decision.target_yaw)
    planner_cfg = cfg.get("planner", {})

    if bool(planner_cfg.get("leave_snap_to_node_center", True)):
        x, y = _get_node_xy(planner, decision.current_node_key, pose)
    else:
        x, y = pose.x, pose.y

    motion.set_pose(x, y, motion.fixed_z, target_yaw)
    return motion.get_pose()


def traveled_along_global(pose: Pose2D, start: Pose2D, global_dir: str) -> float:
    d = str(global_dir).upper()
    dx = float(pose.x) - float(start.x)
    dy = float(pose.y) - float(start.y)
    if d == "E":
        return max(0.0, dx)
    if d == "W":
        return max(0.0, -dx)
    if d == "N":
        return max(0.0, dy)
    if d == "S":
        return max(0.0, -dy)
    return math.hypot(dx, dy)



def make_backtrack_target(planner: DirectionPlanner, decision: PlannerDecision, motion: KinematicRobotMotion) -> Pose2D | None:
    """Return the previous node pose for line-lost backtracking."""
    if not decision or decision.action != "GO" or not decision.current_node_key:
        return None
    node = planner.map.nodes.get(decision.current_node_key)
    if node is None:
        return None
    # Face back into the grid/previous node while returning.
    return_yaw = global_to_yaw(opposite_global_dir(decision.global_dir)) if decision.global_dir else motion.get_pose().yaw
    return Pose2D(float(node.x), float(node.y), motion.fixed_z, return_yaw)

def _global_dir_from_to(src: Pose2D, dst: Pose2D) -> str:
    """Dominant global direction from src to dst."""
    dx = float(dst.x) - float(src.x)
    dy = float(dst.y) - float(src.y)
    if abs(dx) >= abs(dy):
        return "E" if dx >= 0 else "W"
    return "N" if dy >= 0 else "S"


def make_return_home_target(planner: DirectionPlanner, initial_pose: Pose2D, motion: KinematicRobotMotion, cfg) -> Pose2D:
    """Return the final home pose after DFS completes.

    For the generated world, this is normally entry_path.start_xy, i.e. the
    outside end of the entry road. If world.yaml is unavailable, fall back to
    the robot's initial Supervisor pose.
    """
    rh = cfg.get("return_home", {})
    target_mode = str(rh.get("target", "entry_start"))

    if target_mode == "entry_start" and getattr(planner.map, "entry_start_xy", None) is not None:
        x, y = planner.map.entry_start_xy
        # Face along the direction from the grid-side entry node toward the home point.
        src_pose = motion.get_pose()
        if getattr(planner.map, "entry_end_xy", None) is not None:
            ex, ey = planner.map.entry_end_xy
            src_pose = Pose2D(float(ex), float(ey), motion.fixed_z, src_pose.yaw)
        dst_pose = Pose2D(float(x), float(y), motion.fixed_z, src_pose.yaw)
        yaw = global_to_yaw(_global_dir_from_to(src_pose, dst_pose))
        return Pose2D(float(x), float(y), motion.fixed_z, yaw)

    return Pose2D(float(initial_pose.x), float(initial_pose.y), motion.fixed_z, float(initial_pose.yaw))


def register_centered_node_only(planner: DirectionPlanner, pose: Pose2D, detection):
    """Register the current centered node without immediately choosing DFS.

    This allows the marker-revisit mission to reuse the same topology map update
    path while overriding the next movement target.
    """
    active_rel = list(detection.active_dirs or [])
    active_global = [g for _, g in planner._relative_dirs_to_global(active_rel, pose.yaw)]

    node_key = planner.map.register_node(
        pose=pose,
        node_type=getattr(detection, "node_type", "UNKNOWN"),
        observed_global_dirs=active_global,
    )

    if planner.departed_from_node_key and planner.departed_from_node_key != node_key:
        planner.map.add_edge(planner.departed_from_node_key, node_key, planner.last_depart_global_dir)

    planner.current_node_key = node_key
    planner.last_center_pose = Pose2D(pose.x, pose.y, pose.z, pose.yaw)
    planner._sync_dfs_stack(node_key)
    planner.map.save()
    return node_key, active_rel


def commit_decision_departure(planner: DirectionPlanner, decision: PlannerDecision, mark_attempted: bool = True) -> None:
    """Update planner bookkeeping after selecting a GO/STOP decision."""
    planner.last_decision = decision
    if decision.action == "GO":
        planner.departed_from_node_key = decision.current_node_key
        planner.last_depart_global_dir = decision.global_dir
        if mark_attempted and planner.mark_attempted_edges and decision.next_node_key:
            planner.map.mark_planned_edge(decision.current_node_key, decision.next_node_key, decision.global_dir)
    else:
        planner.departed_from_node_key = ""
        planner.last_depart_global_dir = ""
    planner.map.save()


def choose_normal_dfs_decision(planner: DirectionPlanner, node_key: str, pose: Pose2D, active_rel) -> PlannerDecision:
    decision = planner.choose_next_direction(node_key, pose.yaw, active_rel)
    commit_decision_departure(planner, decision, mark_attempted=True)
    return decision



def _parse_grid_path_from_reason(reason: str) -> list[str]:
    """Extract the A* grid path embedded in PlannerDecision.reason.

    GridRoutePlanner.make_decision_to_node() appends ``;grid_path=A->B->C``.
    The pass-through policy uses that path to decide whether a checked-negative
    node is merely a straight bridge node or a node where we must stop/turn.
    """
    text = str(reason or "")
    marker = "grid_path="
    if marker not in text:
        return []
    tail = text.split(marker, 1)[1]
    tail = tail.split(";", 1)[0]
    return [part.strip() for part in tail.split("->") if part.strip()]


def _parse_target_from_reason(reason: str) -> str:
    """Extract ``target=N:x,y`` from a planner reason string if present."""
    text = str(reason or "")
    marker = "target="
    if marker not in text:
        return ""
    tail = text.split(marker, 1)[1]
    return tail.split(";", 1)[0].strip()


def _candidate_node_key_from_pose(planner: DirectionPlanner, pose: Pose2D) -> str:
    try:
        return planner.map.key_from_xy(float(pose.x), float(pose.y))
    except Exception:
        return ""


def _confirmed_marker_node_keys_for_pass_through(aruco_memory=None) -> set[str]:
    out: set[str] = set()
    records = getattr(aruco_memory, "records", {}) if aruco_memory is not None else {}
    for rec in getattr(records, "values", lambda: [])():
        key = str(getattr(rec, "node_key", "") or "")
        if key:
            out.add(key)
    return out


def _active_front_prediction_node_keys(front_cue_manager=None) -> set[str]:
    """Return currently predicted ArUco node keys, used as must-stop nodes."""
    out: set[str] = set()
    if front_cue_manager is None or not hasattr(front_cue_manager, "prediction_records"):
        return out
    try:
        records = list(front_cue_manager.prediction_records(include_confirmed=False))
    except Exception:
        records = []
    for rec in records:
        # Prefer active predictions, but keep best/candidate keys as positive
        # evidence because NodeScanMission also clears negatives from them.
        best = str(getattr(rec, "best_node_key", "") or "")
        if best:
            out.add(best)
        for key in list(getattr(rec, "candidate_node_keys", []) or []):
            key = str(key or "")
            if key:
                out.add(key)
    return out


def _should_pass_through_node(
    *,
    cfg,
    candidate_node_key: str,
    detection,
    pose: Pose2D,
    active_decision: PlannerDecision,
    route_planner: GridRoutePlanner,
    node_scan_mission: "NodeScanMission",
    aruco_memory=None,
    revisit_mission=None,
    front_cue_manager=None,
) -> tuple[bool, str, str]:
    """Decide whether the current detected node can be crossed without stopping.

    This is intentionally conservative.  A node is skipped only when it is
    already marked no-ArUco in the predicted/negative marker map and the current
    A* route passes through it in a straight line.  Target nodes, positive
    predicted nodes, confirmed-marker nodes, and turn nodes still force a stop.

    Returns ``(should_pass, reason, next_route_node_after_candidate)``.
    """
    pt_cfg = cfg.get("node_pass_through", {}) or {}
    if not bool(pt_cfg.get("enabled", True)):
        return False, "pass_through_disabled", ""
    if bool(pt_cfg.get("only_before_all_markers_found", True)):
        if getattr(aruco_memory, "complete", False) or bool(getattr(revisit_mission, "started", False)):
            return False, "pass_through_phase2_disabled", ""
    if not candidate_node_key:
        return False, "pass_through_no_candidate_key", ""
    if not active_decision or active_decision.action != "GO":
        return False, "pass_through_no_active_go_decision", ""

    negative = set(getattr(node_scan_mission, "negative_node_keys", set()) or set())
    positive = set(getattr(node_scan_mission, "positive_node_keys", set()) or set())
    positive |= _active_front_prediction_node_keys(front_cue_manager)
    confirmed = _confirmed_marker_node_keys_for_pass_through(aruco_memory)
    # Positive/confirmed evidence overrides stale negative labels.
    negative = negative - positive - confirmed

    if bool(pt_cfg.get("skip_negative_nodes_only", True)) and candidate_node_key not in negative:
        return False, f"pass_through_not_negative;node={candidate_node_key}", ""
    if bool(pt_cfg.get("positive_nodes_must_stop", True)) and candidate_node_key in positive:
        return False, f"pass_through_positive_stop;node={candidate_node_key}", ""
    if bool(pt_cfg.get("confirmed_marker_nodes_must_stop", True)) and candidate_node_key in confirmed:
        return False, f"pass_through_confirmed_marker_stop;node={candidate_node_key}", ""

    target_key = _parse_target_from_reason(active_decision.reason)
    if bool(pt_cfg.get("target_nodes_must_stop", True)):
        if candidate_node_key == target_key or candidate_node_key == active_decision.next_node_key and target_key == candidate_node_key:
            return False, f"pass_through_target_stop;node={candidate_node_key}", ""

    path = _parse_grid_path_from_reason(active_decision.reason)
    if bool(pt_cfg.get("require_grid_path", True)) and len(path) < 3:
        return False, "pass_through_no_multi_node_grid_path", ""
    if candidate_node_key not in path:
        return False, f"pass_through_node_not_on_route;node={candidate_node_key}", ""

    idx = path.index(candidate_node_key)
    if idx <= 0 or idx >= len(path) - 1:
        return False, f"pass_through_route_endpoint_stop;idx={idx}", ""

    prev_key = path[idx - 1]
    next_key = path[idx + 1]
    try:
        incoming_dir = route_planner.global_dir_between_nodes(prev_key, candidate_node_key)
        outgoing_dir = route_planner.global_dir_between_nodes(candidate_node_key, next_key)
    except Exception:
        return False, "pass_through_dir_calc_failed", ""

    if bool(pt_cfg.get("require_straight_route", True)) and incoming_dir != outgoing_dir:
        return False, f"pass_through_turn_required;in={incoming_dir};out={outgoing_dir}", next_key

    if bool(pt_cfg.get("require_front_arm", True)) and "front" not in set(getattr(detection, "active_dirs", []) or []):
        return False, "pass_through_no_front_arm", next_key

    if bool(pt_cfg.get("require_same_heading", True)):
        try:
            from .map_graph import yaw_to_global_dir
            heading = yaw_to_global_dir(float(pose.yaw))
        except Exception:
            heading = str(active_decision.global_dir or "").upper()
        if heading and outgoing_dir != heading:
            return False, f"pass_through_heading_mismatch;heading={heading};out={outgoing_dir}", next_key

    return True, f"pass_through_negative_straight;node={candidate_node_key};next={next_key}", next_key


def _record_pass_through_node(
    *,
    planner: DirectionPlanner,
    pose: Pose2D,
    detection,
    node_key: str,
    global_dir: str,
    active_decision: PlannerDecision,
    next_route_node: str,
    cfg,
) -> str:
    """Record a no-stop bridge node in the topology bookkeeping.

    We do not run route planning here.  We only keep the map/edge history sane
    while the robot physically passes through an already-checked-negative node.
    """
    pt_cfg = cfg.get("node_pass_through", {}) or {}
    if not bool(pt_cfg.get("record_pass_through_nodes", True)):
        return node_key

    active_rel = list(getattr(detection, "active_dirs", []) or [])
    active_global = [g for _, g in planner._relative_dirs_to_global(active_rel, pose.yaw)]
    registered_key = planner.map.register_node(
        pose=pose,
        node_type=getattr(detection, "node_type", "PASS_THROUGH"),
        observed_global_dirs=active_global,
    )

    if planner.departed_from_node_key and planner.departed_from_node_key != registered_key:
        planner.map.add_edge(planner.departed_from_node_key, registered_key, global_dir)

    planner.current_node_key = registered_key
    planner.last_center_pose = Pose2D(pose.x, pose.y, pose.z, pose.yaw)
    planner.departed_from_node_key = registered_key
    planner.last_depart_global_dir = global_dir

    # Keep active_decision aligned with the new bridge node.  This improves
    # recovery/backtracking behavior and makes debug overlays less confusing.
    if next_route_node:
        active_decision.current_node_key = registered_key
        active_decision.next_node_key = next_route_node
        try:
            from .map_graph import global_to_yaw
            active_decision.global_dir = global_dir
            active_decision.target_yaw = global_to_yaw(global_dir)
            # Because pass-through is allowed only for straight routes, the
            # relative direction should remain front in normal operation.
            active_decision.relative_dir = "front"
        except Exception:
            pass

    planner.last_decision = active_decision
    planner.map.save()
    return registered_key


class NodeScanMission:
    """Selective node scan used before choosing the next Phase-1 route.

    Older behavior rotated through every configured global heading at every new
    node.  That is wasteful at corner/T nodes and also makes the robot look back
    toward already visited nodes.

    This version builds a per-node scan list from the *currently visible node
    arms* and removes directions that are already known/visited/outside.  The
    scan therefore focuses on useful unexplored exits only.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.scan_cfg = cfg.get("node_scan", {}) or {}
        self.enabled = bool(self.scan_cfg.get("enabled", True))
        self.only_before_all_markers_found = bool(self.scan_cfg.get("only_before_all_markers_found", True))
        self.skip_when_revisit_started = bool(self.scan_cfg.get("skip_when_revisit_started", True))
        self.once_per_node = bool(self.scan_cfg.get("once_per_node", True))
        self.hold_frames_per_direction = max(1, int(self.scan_cfg.get("hold_frames_per_direction", 6)))
        self.default_directions = [str(d).upper() for d in self.scan_cfg.get("directions", ["N", "E", "S", "W"])]
        self.default_directions = [d for d in self.default_directions if d in {"E", "N", "W", "S"}] or ["N", "E", "S", "W"]
        self.scan_at_entry_node = bool(self.scan_cfg.get("scan_at_entry_node", True))

        # Smart-scan filters.
        self.scan_only_active_node_dirs = bool(self.scan_cfg.get("scan_only_active_node_dirs", True))
        self.skip_known_neighbor_nodes = bool(self.scan_cfg.get("skip_known_neighbor_nodes", True))
        self.skip_visited_edges = bool(self.scan_cfg.get("skip_visited_edges", True))
        self.skip_failed_edges = bool(self.scan_cfg.get("skip_failed_edges", True))
        self.skip_outside_grid_dirs = bool(self.scan_cfg.get("skip_outside_grid_dirs", True))
        self.skip_entry_node_neighbor = bool(self.scan_cfg.get("skip_entry_node_neighbor", True))
        self.scan_current_heading_first = bool(self.scan_cfg.get("scan_current_heading_first", True))

        # Observation-aware scan memory.
        # These sets are map-node level labels, not confirmed ArUco memory.
        # negative_node_keys means: this node/area has been looked at during a
        # scan and no currently unconfirmed front-camera ArUco cue pointed there.
        self.mark_negative_from_scan = bool(self.scan_cfg.get("mark_negative_from_scan", True))
        self.skip_observed_negative_nodes = bool(self.scan_cfg.get("skip_observed_negative_nodes", True))
        # Forward depth and side-width for negative observation marking.
        # Example: forward=1, side_width=1 while looking N marks the next-row
        # nodes at x-1, x, x+1 grid columns.
        self.negative_visibility_steps = max(1, int(self.scan_cfg.get("negative_visibility_steps", 3)))
        self.negative_visibility_side_width_steps = max(
            0,
            int(self.scan_cfg.get("negative_visibility_side_width_steps", 0)),
        )
        # Side-width/diagonal negative marking should normally apply only when
        # the robot has actually rotated away from the heading it had at the
        # start of this node scan.  Looking straight ahead should not mark
        # diagonal nodes as checked-negative.
        self.negative_side_width_only_when_rotated = bool(
            self.scan_cfg.get("negative_side_width_only_when_rotated", True)
        )
        self.negative_side_width_turn_mode = str(
            self.scan_cfg.get("negative_side_width_turn_mode", "orthogonal_only")
        ).lower()
        self.clear_negative_when_predicted = bool(self.scan_cfg.get("clear_negative_when_predicted", True))
        # If a node has already been semantically checked as no-ArUco, do not
        # spend another scan cycle there when the robot reaches it as a bridge.
        self.skip_current_negative_node = bool(self.scan_cfg.get("skip_current_negative_node", True))
        self.negative_node_keys: set[str] = set()
        self.observed_node_keys: set[str] = set()
        self.positive_node_keys: set[str] = set()
        self.observed_edges: set[tuple[str, str]] = set()
        self.last_observation_reason = "no_observation_yet"

        self.active = False
        self.node_key = ""
        self.direction_index = 0
        self.hold_count = 0
        self.scanned_node_keys: set[str] = set()
        self.directions: list[str] = []
        self._pending_node_key = ""
        self._pending_directions: list[str] = []
        self._pending_reference_global_dir = ""
        self.scan_reference_global_dir = ""
        self.last_reason = "not_started"

    def _active_global_dirs(self, node_key: str, pose: Pose2D | None, active_rel, planner: DirectionPlanner | None) -> list[str]:
        if not self.scan_only_active_node_dirs:
            return list(self.default_directions)
        if pose is None or planner is None:
            return list(self.default_directions)
        out: list[str] = []
        for rel, g in planner._relative_dirs_to_global(list(active_rel or []), pose.yaw):
            g = str(g).upper()
            if g in {"E", "N", "W", "S"} and g not in out:
                out.append(g)
        return out or list(self.default_directions)

    def _sort_scan_dirs(self, dirs: list[str], pose: Pose2D | None) -> list[str]:
        ordered = [d for d in self.default_directions if d in set(dirs)]
        # Put the current heading first so the robot does not rotate needlessly
        # before checking what the front camera is already looking at.
        if self.scan_current_heading_first and pose is not None:
            try:
                from .map_graph import yaw_to_global_dir
                heading = yaw_to_global_dir(pose.yaw)
                if heading in ordered:
                    ordered = [heading] + [d for d in ordered if d != heading]
            except Exception:
                pass
        return ordered

    def _pose_heading_dir(self, pose: Pose2D | None) -> str:
        if pose is None:
            return ""
        try:
            from .map_graph import yaw_to_global_dir
            return str(yaw_to_global_dir(pose.yaw)).upper()
        except Exception:
            return ""

    def _turn_quadrants(self, reference_dir: str, scan_dir: str) -> int | None:
        dirs = ["E", "N", "W", "S"]
        ref = str(reference_dir or "").upper()
        cur = str(scan_dir or "").upper()
        if ref not in dirs or cur not in dirs:
            return None
        return (dirs.index(cur) - dirs.index(ref)) % 4

    def _side_width_for_scan_dir(self, scan_dir: str, reference_dir: str = "") -> int:
        """Return side/diagonal negative width for this scan direction.

        The front camera can only validate side-adjacent/diagonal nodes after
        the robot rotates to that direction.  Therefore, with the default
        ``negative_side_width_only_when_rotated=True``, the initial straight
        heading at a node uses width 0, while a left/right 90-degree scan uses
        ``negative_visibility_side_width_steps``.
        """
        width = max(0, int(self.negative_visibility_side_width_steps))
        if width <= 0:
            return 0
        if not self.negative_side_width_only_when_rotated:
            return width

        ref = str(reference_dir or self.scan_reference_global_dir or self._pending_reference_global_dir or "").upper()
        delta = self._turn_quadrants(ref, str(scan_dir).upper())
        if delta is None:
            return 0
        if delta == 0:
            return 0
        if self.negative_side_width_turn_mode in {"orthogonal_only", "left_right", "90_only"}:
            return width if delta in {1, 3} else 0
        if self.negative_side_width_turn_mode in {"any_rotation", "rotated"}:
            return width if delta != 0 else 0
        return width if delta in {1, 3} else 0

    def _visible_node_keys_along_dir(
        self,
        node_key: str,
        global_dir: str,
        planner: DirectionPlanner | None,
        max_steps: int | None = None,
        side_width_steps: int | None = None,
    ) -> list[str]:
        """Return map node keys visible along one global scan direction.

        This is a coarse semantic visibility model for the competition grid:
        if the front camera has scanned a direction from a centered node and no
        ArUco cue is active in that corridor, the first few node candidates in
        that direction can be marked as checked-negative.
        """
        if planner is None or not node_key:
            return []
        topo = getattr(planner, "map", None)
        if topo is None:
            return []
        d = str(global_dir).upper()
        if d not in {"E", "N", "W", "S"}:
            return []

        # Get current node coordinate from topology when possible, otherwise
        # parse the canonical node key directly.
        if node_key in getattr(topo, "nodes", {}):
            base = topo.nodes[node_key]
            x0, y0 = float(base.x), float(base.y)
        else:
            try:
                body = str(node_key).replace("N:", "", 1)
                xs, ys = body.split(",", 1)
                x0, y0 = float(xs), float(ys)
            except Exception:
                return []

        # Forward unit vector for the scan direction and lateral unit vector
        # for the camera side-width.  side_width=0 means only the center ray.
        # side_width=1 means one grid column/row to the left and right of the
        # center ray is treated as observed as well.
        if d == "E":
            fx, fy = 1.0, 0.0
            lx, ly = 0.0, 1.0
        elif d == "W":
            fx, fy = -1.0, 0.0
            lx, ly = 0.0, -1.0
        elif d == "N":
            fx, fy = 0.0, 1.0
            lx, ly = -1.0, 0.0
        elif d == "S":
            fx, fy = 0.0, -1.0
            lx, ly = 1.0, 0.0
        else:
            return []

        grid_dx = float(getattr(topo, "grid_dx", 1.0))
        grid_dy = float(getattr(topo, "grid_dy", 1.0))
        steps = max(1, int(max_steps if max_steps is not None else self.negative_visibility_steps))
        if side_width_steps is None:
            side_width = self._side_width_for_scan_dir(d)
        else:
            side_width = max(0, int(side_width_steps))

        out: list[str] = []
        for i in range(1, steps + 1):
            blocked_center_ray = False
            for side in range(-side_width, side_width + 1):
                x = x0 + fx * grid_dx * i + lx * grid_dx * side
                y = y0 + fy * grid_dy * i + ly * grid_dy * side
                try:
                    if topo.xy_is_outside_grid(x, y, margin=topo.grid_snap_tolerance_m * 0.2):
                        # If the center ray itself leaves the grid, deeper
                        # forward steps are also outside.  Side rays can fall
                        # outside near boundaries without blocking the center.
                        if side == 0:
                            blocked_center_ray = True
                        continue
                    key = topo.key_from_xy(x, y)
                except Exception:
                    key = f"N:{x:.2f},{y:.2f}"
                if key not in out:
                    out.append(key)
            if blocked_center_ray:
                break
        return out

    def _predicted_unconfirmed_node_keys(self, front_cue_manager=None, aruco_memory=None) -> set[str]:
        confirmed_ids = set(getattr(aruco_memory, "records", {}).keys()) if aruco_memory is not None else set()
        out: set[str] = set()
        if front_cue_manager is None or not hasattr(front_cue_manager, "prediction_records"):
            return out
        try:
            records = list(front_cue_manager.prediction_records(include_confirmed=False))
        except Exception:
            records = []
        for rec in records:
            try:
                marker_id = int(getattr(rec, "marker_id", -1))
            except Exception:
                marker_id = -1
            if marker_id in confirmed_ids:
                continue
            # Prefer live/stable predictions.  Persistent stale predictions are
            # still useful for avoiding false negatives, but they should not be
            # allowed to grow without bound.
            keys = []
            best = str(getattr(rec, "best_node_key", "") or "")
            if best:
                keys.append(best)
            keys.extend(list(getattr(rec, "candidate_node_keys", []) or []))
            for key in keys:
                key = str(key or "")
                if key:
                    out.add(key)
        return out

    def _confirmed_marker_node_keys(self, aruco_memory=None) -> set[str]:
        out: set[str] = set()
        records = getattr(aruco_memory, "records", {}) if aruco_memory is not None else {}
        for rec in getattr(records, "values", lambda: [])():
            key = str(getattr(rec, "node_key", "") or "")
            if key:
                out.add(key)
        return out

    def refresh_positive_predictions(self, front_cue_manager=None, aruco_memory=None) -> None:
        """Keep semantic labels consistent with current predictions/confirmed markers.

        A node previously marked as negative must be reopened immediately if the
        front camera later predicts an unconfirmed ArUco there, or if the down
        camera confirms a marker there.  This prevents the no-ArUco map from
        blocking a newly detected marker candidate.
        """
        positives = self._predicted_unconfirmed_node_keys(front_cue_manager, aruco_memory)
        positives |= self._confirmed_marker_node_keys(aruco_memory)
        if not positives:
            return
        self.positive_node_keys.update(positives)
        if self.clear_negative_when_predicted:
            self.negative_node_keys.difference_update(positives)
        self.observed_node_keys.update(positives)

    def record_scan_observation(
        self,
        node_key: str,
        global_dir: str,
        planner: DirectionPlanner | None,
        front_cue_manager=None,
        aruco_memory=None,
    ) -> None:
        """Mark scanned grid nodes as positive/negative for future scan skipping.

        Called only after a scan direction has been aligned and held for the
        configured number of frames.  If no unconfirmed front-camera prediction
        points into the visible corridor, the corridor is tagged as negative.
        Later nodes can skip looking back into these already-negative locations.
        """
        if not self.mark_negative_from_scan or not node_key or not global_dir:
            return
        g = str(global_dir).upper()
        visible = self._visible_node_keys_along_dir(node_key, g, planner)
        if not visible:
            self.last_observation_reason = f"scan_observe_empty;node={node_key};dir={g}"
            return

        predicted = self._predicted_unconfirmed_node_keys(front_cue_manager, aruco_memory)
        confirmed_nodes = self._confirmed_marker_node_keys(aruco_memory)
        visible_set = set(visible)
        positives = (visible_set & predicted) | (visible_set & confirmed_nodes)

        self.observed_edges.add((str(node_key), g))
        self.observed_node_keys.update(visible_set)

        if positives:
            self.positive_node_keys.update(positives)
            if self.clear_negative_when_predicted:
                self.negative_node_keys.difference_update(positives)
            self.last_observation_reason = (
                f"scan_observe_positive;node={node_key};dir={g};"
                f"pos={','.join(sorted(positives))}"
            )
            return

        # No marker cue in this corridor: mark all visible, unconfirmed nodes as
        # checked-negative.  Do not mark the current node; it may already contain
        # a down-camera-confirmed marker.
        negatives = {k for k in visible_set if k not in confirmed_nodes and k != node_key}
        self.negative_node_keys.update(negatives)
        self.last_observation_reason = (
            f"scan_observe_negative;node={node_key};dir={g};"
            f"neg={len(negatives)}"
        )

    def _filtered_scan_dirs(
        self,
        node_key: str,
        pose: Pose2D | None,
        active_rel,
        planner: DirectionPlanner | None,
        route_planner: GridRoutePlanner | None = None,
    ) -> list[str]:
        if planner is None or not node_key:
            return []
        topo = getattr(planner, "map", None)
        if topo is None or node_key not in getattr(topo, "nodes", {}):
            return []

        out: list[str] = []
        for g in self._active_global_dirs(node_key, pose, active_rel, planner):
            try:
                neighbor = topo.neighbor_key_from_direction(node_key, g)
            except Exception:
                continue

            if self.skip_outside_grid_dirs and topo.candidate_goes_outside_grid(node_key, g):
                continue
            if self.skip_entry_node_neighbor and hasattr(topo, "is_entry_node_key") and topo.is_entry_node_key(neighbor):
                continue
            if self.skip_failed_edges and topo.edge_failed(node_key, neighbor):
                continue
            if self.skip_visited_edges and topo.edge_visited(node_key, neighbor):
                continue
            if self.skip_known_neighbor_nodes and topo.node_known(neighbor):
                continue
            if self.skip_observed_negative_nodes:
                # If this exact look direction was already scanned from this
                # node, or the first/few nodes in this corridor were previously
                # checked-negative from another node, do not rotate back to it.
                if (str(node_key), str(g).upper()) in self.observed_edges:
                    continue
                if neighbor in self.negative_node_keys:
                    continue
                visible = self._visible_node_keys_along_dir(node_key, g, planner)
                if visible and all(k in self.negative_node_keys for k in visible):
                    continue

            if g not in out:
                out.append(g)

        return self._sort_scan_dirs(out, pose)

    def should_scan(
        self,
        node_key: str,
        pose: Pose2D | None = None,
        active_rel=None,
        planner: DirectionPlanner | None = None,
        aruco_memory=None,
        revisit_mission=None,
        route_planner: GridRoutePlanner | None = None,
    ) -> bool:
        if not self.enabled or not node_key:
            return False
        if self.skip_current_negative_node and str(node_key) in self.negative_node_keys:
            self.scanned_node_keys.add(str(node_key))
            self.last_reason = f"node_scan_skipped_current_negative;node={node_key}"
            return False
        if self.only_before_all_markers_found and getattr(aruco_memory, "complete", False):
            return False
        if self.skip_when_revisit_started and bool(getattr(revisit_mission, "started", False)):
            return False
        if self.once_per_node and node_key in self.scanned_node_keys:
            return False
        if not self.scan_at_entry_node and route_planner is not None:
            try:
                if node_key == route_planner.entry_node_key():
                    return False
            except Exception:
                pass

        self._pending_reference_global_dir = self._pose_heading_dir(pose)
        dirs = self._filtered_scan_dirs(
            node_key=node_key,
            pose=pose,
            active_rel=active_rel,
            planner=planner,
            route_planner=route_planner,
        )
        self._pending_node_key = str(node_key)
        self._pending_directions = dirs
        if not dirs:
            self.scanned_node_keys.add(str(node_key))
            self.last_reason = f"node_scan_skipped_no_useful_dirs;node={node_key}"
            return False
        self.last_reason = f"node_scan_ready;node={node_key};dirs={','.join(dirs)}"
        return True

    def start(self, node_key: str, directions: list[str] | None = None) -> None:
        self.active = True
        self.node_key = str(node_key)
        self.direction_index = 0
        self.hold_count = 0
        if directions is not None:
            self.directions = [str(d).upper() for d in directions if str(d).upper() in {"E", "N", "W", "S"}]
        elif self._pending_node_key == self.node_key and self._pending_directions:
            self.directions = list(self._pending_directions)
        else:
            self.directions = list(self.default_directions)
        if not self.directions:
            self.active = False
            self.scanned_node_keys.add(self.node_key)
            self.last_reason = f"node_scan_skipped_empty_dirs;node={self.node_key}"
            return
        self.scan_reference_global_dir = self._pending_reference_global_dir
        if not self.scan_reference_global_dir and self.directions:
            self.scan_reference_global_dir = self.directions[0]
        self.last_reason = (
            f"node_scan_started;node={self.node_key};dirs={','.join(self.directions)};"
            f"ref={self.scan_reference_global_dir or '?'}"
        )

    def current_global_dir(self) -> str:
        if not self.directions:
            return "N"
        idx = max(0, min(self.direction_index, len(self.directions) - 1))
        return self.directions[idx]

    def reset_hold(self) -> None:
        self.hold_count = 0

    def on_aligned_frame(self) -> bool:
        """Advance the scan when the current direction has been held long enough.

        Returns True when the whole node scan is complete.
        """
        if not self.active:
            return True
        self.hold_count += 1
        if self.hold_count < self.hold_frames_per_direction:
            return False

        done_dir = self.current_global_dir()
        self.direction_index += 1
        self.hold_count = 0
        if self.direction_index >= len(self.directions):
            self.active = False
            if self.node_key:
                self.scanned_node_keys.add(self.node_key)
            self.last_reason = f"node_scan_complete;node={self.node_key};dirs={','.join(self.directions)}"
            return True

        self.last_reason = (
            f"node_scan_next_dir;node={self.node_key};"
            f"done={done_dir};next={self.current_global_dir()}"
        )
        return False

    def status_text(self) -> str:
        if not self.enabled:
            return "node_scan: disabled"
        obs = (
            f"obs={len(self.observed_node_keys)} "
            f"neg={len(self.negative_node_keys)} "
            f"pos={len(self.positive_node_keys)} "
            f"vis={self.negative_visibility_steps}x{self.negative_visibility_side_width_steps}"
            f" rot_side={self.negative_side_width_only_when_rotated}"
            f" ref={self.scan_reference_global_dir or self._pending_reference_global_dir or '?'}"
        )
        if not self.active:
            return (
                f"node_scan: idle scanned={len(self.scanned_node_keys)} {obs} "
                f"reason={self.last_reason} obs_reason={self.last_observation_reason}"
            )
        return (
            f"node_scan: node={self.node_key} dir={self.current_global_dir()} "
            f"idx={self.direction_index + 1}/{len(self.directions)} "
            f"hold={self.hold_count}/{self.hold_frames_per_direction} "
            f"scanned={len(self.scanned_node_keys)} {obs}"
        )


def build_reverse_marker_node_targets(aruco_memory: ArucoMarkerMemory, cfg):
    """Return only ArUco-marker nodes in reverse discovery order.

    Before all markers are found, DFS may visit many ordinary grid nodes.
    After all markers are found, the revisit mission ignores those ordinary
    nodes as mission targets.  This helper builds a target list consisting only
    of nodes where at least one ArUco marker was recorded.

    If multiple marker IDs are bound to the same node, the node is visited once
    by default.  The representative record keeps the marker ID that appears
    latest in the reverse discovery order, which is useful for logging.
    """
    marker_revisit_cfg = cfg.get("marker_revisit", {}) or {}
    unique_nodes_only = bool(marker_revisit_cfg.get("unique_nodes_only", True))

    targets = []
    seen_node_keys = set()
    for rec in aruco_memory.reverse_targets():
        if not rec.node_key:
            continue
        if unique_nodes_only and rec.node_key in seen_node_keys:
            continue
        seen_node_keys.add(rec.node_key)
        targets.append(rec)
    return targets


class MarkerRevisitMission:
    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = bool((cfg.get("marker_revisit", {}) or {}).get("enabled", True))
        self.started = False
        self.completed = False
        self.targets = []
        self.index = 0
        self.visited_marker_ids = []
        self.visited_node_keys = []

    def start(self, targets) -> None:
        self.targets = list(targets or [])
        self.index = 0
        self.started = True
        self.completed = len(self.targets) == 0
        self.visited_marker_ids = []
        self.visited_node_keys = []

    def current(self):
        if self.completed or self.index >= len(self.targets):
            return None
        return self.targets[self.index]

    def all_marker_node_keys(self) -> set[str]:
        """All ArUco marker node keys in the reverse mission target set."""
        out = set()
        for rec in self.targets:
            key = getattr(rec, "node_key", "")
            if key:
                out.add(key)
        return out

    def forbidden_node_keys_for_route(self, start_key: str = "", goal_key: str = "") -> set[str]:
        """Marker nodes that cannot be used as intermediate grid nodes.

        Phase 2 rule:
        - ordinary grid nodes are freely reusable;
        - the current start node is allowed because the drone may already be on it;
        - the current goal node is allowed because it is the next marker target;
        - every other ArUco marker node is forbidden.

        This prevents both order skipping and revisiting an already completed
        marker node as a pass-through node.
        """
        forbidden = self.all_marker_node_keys()
        if start_key:
            forbidden.discard(start_key)
        if goal_key:
            forbidden.discard(goal_key)
        return forbidden

    def future_forbidden_node_keys(self) -> set[str]:
        """Backward-compatible alias for debug views.

        Older code only blocked future marker nodes.  The new grid-return planner
        blocks all non-start/non-goal marker nodes, but this method is kept so
        existing debug code can still call it safely.
        """
        current = self.current()
        current_key = getattr(current, "node_key", "") if current is not None else ""
        return self.forbidden_node_keys_for_route(start_key="", goal_key=current_key)

    def is_non_current_marker_node(self, node_key: str) -> bool:
        if not node_key or node_key not in self.all_marker_node_keys():
            return False
        cur = self.current()
        cur_key = getattr(cur, "node_key", "") if cur is not None else ""
        return bool(node_key != cur_key)

    def is_future_marker_node(self, node_key: str) -> bool:
        # Kept for compatibility with earlier runtime logic.
        return self.is_non_current_marker_node(node_key)

    def advance_if_current_node(self, node_key: str):
        arrived = []
        while self.index < len(self.targets) and self.targets[self.index].node_key == node_key:
            rec = self.targets[self.index]
            self.visited_marker_ids.append(rec.marker_id)
            self.visited_node_keys.append(rec.node_key)
            arrived.append(rec)
            self.index += 1
        if self.index >= len(self.targets):
            self.completed = True
        return arrived

    def status_text(self) -> str:
        if not self.started:
            return "revisit: not_started"
        return f"revisit: {self.index}/{len(self.targets)} marker-nodes done"


class MarkerHuntMission:
    """A* marker-hunt policy used before all ArUco markers are confirmed.

    This is Step 4 exploration assistance.  It does not replace the final
    reverse-order marker revisit mission.  It only decides where to go next
    while ``ArucoMarkerMemory`` is still incomplete.

    Policy:
    - front-camera predicted marker records are treated as *candidate* targets;
    - already confirmed marker IDs are ignored;
    - if at least one valid predicted target exists, choose the nearest one by
      GridRoutePlanner shortest path and move one grid step toward it;
    - if no safe A* marker target exists, runtime falls back to the existing DFS;
    - if the drone reaches a predicted node but the down camera does not confirm
      that marker ID, that predicted target is temporarily rejected to avoid an
      infinite loop.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.hunt_cfg = cfg.get("marker_hunt", {}) or {}
        self.enabled = bool(self.hunt_cfg.get("enabled", True))
        self.min_confidence = float(self.hunt_cfg.get("min_prediction_confidence", 0.15))
        self.min_score = float(self.hunt_cfg.get("min_prediction_score", 0.0))
        self.prioritize_active_predictions = bool(self.hunt_cfg.get("prioritize_active_predictions", True))
        self.start_with_any_prediction = bool(self.hunt_cfg.get("start_with_any_prediction", True))
        self.global_hunt_when_known_count_reaches_expected = bool(
            self.hunt_cfg.get("global_hunt_when_known_count_reaches_expected", True)
        )
        self.lock_target_until_reached = bool(self.hunt_cfg.get("lock_target_until_reached", True))
        self.ignore_current_node_as_target = bool(self.hunt_cfg.get("ignore_current_node_as_target", True))
        self.allow_target_replan = bool(self.hunt_cfg.get("allow_target_replan", True))
        self.require_next_dir_active = bool(self.hunt_cfg.get("require_next_dir_active", True))
        self.fallback_to_dfs = bool(self.hunt_cfg.get("fallback_to_dfs", True))
        self.reject_unconfirmed_on_arrival = bool(self.hunt_cfg.get("reject_unconfirmed_on_arrival", True))
        # Step 5: choose marker targets using the smoothed A* cost.  This favors
        # routes with fewer turns when several candidate markers are reachable.
        self.prefer_straight_targets = bool(self.hunt_cfg.get("prefer_straight_targets", True))

        self.active_target_marker_id: int | None = None
        self.active_target_node_key: str = ""
        self.checked_false_targets: set[tuple[int, str]] = set()
        self.last_reason: str = "not_started"
        self.last_mode: str = "idle"
        self.last_known_count: int = 0
        self.last_candidate_count: int = 0

    def _records(self, front_cue_manager, aruco_memory) -> list:
        if front_cue_manager is None or not hasattr(front_cue_manager, "prediction_records"):
            return []
        confirmed_ids = set(getattr(aruco_memory, "records", {}).keys()) if aruco_memory is not None else set()
        out = []
        for rec in front_cue_manager.prediction_records(include_confirmed=False):
            marker_id = int(getattr(rec, "marker_id", -1))
            node_key = str(getattr(rec, "best_node_key", "") or "")
            if marker_id < 0 or not node_key:
                continue
            if marker_id in confirmed_ids:
                continue
            if (marker_id, node_key) in self.checked_false_targets:
                continue
            if float(getattr(rec, "confidence", 0.0)) < self.min_confidence:
                continue
            if float(getattr(rec, "score", 0.0)) < self.min_score:
                continue
            out.append(rec)
        return out

    def known_marker_count(self, front_cue_manager, aruco_memory) -> int:
        confirmed_ids = set(getattr(aruco_memory, "records", {}).keys()) if aruco_memory is not None else set()
        predicted_ids = set()
        if front_cue_manager is not None and hasattr(front_cue_manager, "prediction_records"):
            for rec in front_cue_manager.prediction_records(include_confirmed=False):
                mid = int(getattr(rec, "marker_id", -1))
                if mid >= 0:
                    predicted_ids.add(mid)
        return len(confirmed_ids | predicted_ids)

    def expected_count(self, aruco_memory) -> int:
        return int(getattr(aruco_memory, "expected_count", 0) or 0)

    def on_centered_node(self, node_key: str, aruco_memory) -> None:
        """Reject a predicted target if we arrived but did not confirm it."""
        if not self.reject_unconfirmed_on_arrival:
            return
        if not self.active_target_marker_id or not self.active_target_node_key:
            return
        if node_key != self.active_target_node_key:
            return
        confirmed_ids = set(getattr(aruco_memory, "records", {}).keys()) if aruco_memory is not None else set()
        if self.active_target_marker_id in confirmed_ids:
            self.last_reason = f"marker_hunt_confirmed_target_id={self.active_target_marker_id}"
        else:
            self.checked_false_targets.add((int(self.active_target_marker_id), str(self.active_target_node_key)))
            self.last_reason = (
                f"marker_hunt_reject_unconfirmed;id={self.active_target_marker_id};"
                f"node={self.active_target_node_key}"
            )
        self.active_target_marker_id = None
        self.active_target_node_key = ""

    def _path_rank(
        self,
        route_planner: GridRoutePlanner,
        start_key: str,
        goal_key: str,
        pose: Pose2D | None = None,
        forbidden_nodes: set[str] | None = None,
    ) -> tuple[float, int]:
        """Return (smoothed_cost, hop_count) for marker target ranking."""
        start_dir = ""
        if pose is not None:
            try:
                from .map_graph import yaw_to_global_dir
                start_dir = yaw_to_global_dir(pose.yaw)
            except Exception:
                start_dir = ""
        try:
            path = route_planner.shortest_path(
                start_key,
                goal_key,
                forbidden_nodes=set(forbidden_nodes or set()),
                start_global_dir=start_dir,
            )
        except Exception:
            return float("inf"), 999999
        if not path:
            return float("inf"), 999999
        hop_count = max(0, len(path) - 1)
        if self.prefer_straight_targets and hasattr(route_planner, "path_cost"):
            try:
                return float(route_planner.path_cost(path, start_global_dir=start_dir)), hop_count
            except Exception:
                pass
        return float(hop_count), hop_count

    def _path_len(self, route_planner: GridRoutePlanner, start_key: str, goal_key: str) -> int:
        """Backward-compatible hop-count helper."""
        _cost, hops = self._path_rank(route_planner, start_key, goal_key, pose=None)
        return hops

    def _select_target(
        self,
        current_key: str,
        pose: Pose2D,
        route_planner: GridRoutePlanner,
        records: list,
        use_global_hunt: bool,
        forbidden_nodes: set[str] | None = None,
    ):
        if not records:
            return None

        # Keep current target if configured and still valid.
        if self.lock_target_until_reached and self.active_target_marker_id is not None and self.active_target_node_key:
            for rec in records:
                if int(getattr(rec, "marker_id", -1)) == self.active_target_marker_id:
                    if str(getattr(rec, "best_node_key", "") or "") == self.active_target_node_key:
                        if not (self.ignore_current_node_as_target and current_key == self.active_target_node_key):
                            return rec

        def sort_key(rec):
            node_key = str(getattr(rec, "best_node_key", "") or "")
            path_cost, path_len = self._path_rank(route_planner, current_key, node_key, pose=pose, forbidden_nodes=forbidden_nodes)
            active_rank = 0 if bool(getattr(rec, "active_now", False)) else 1
            if not self.prioritize_active_predictions or use_global_hunt:
                active_rank = 0
            return (
                path_cost,
                path_len,
                active_rank,
                -float(getattr(rec, "confidence", 0.0)),
                -float(getattr(rec, "score", 0.0)),
                int(getattr(rec, "marker_id", 999999)),
            )

        candidates = []
        for rec in records:
            node_key = str(getattr(rec, "best_node_key", "") or "")
            if not node_key:
                continue
            if self.ignore_current_node_as_target and node_key == current_key:
                continue
            path_cost, path_len = self._path_rank(route_planner, current_key, node_key, pose=pose, forbidden_nodes=forbidden_nodes)
            if path_len >= 999999 or path_cost == float("inf"):
                continue
            candidates.append(rec)
        if not candidates:
            return None
        return min(candidates, key=sort_key)

    def make_decision(
        self,
        current_key: str,
        pose: Pose2D,
        active_rel,
        front_cue_manager,
        aruco_memory,
        route_planner: GridRoutePlanner,
        forbidden_nodes: set[str] | None = None,
    ) -> PlannerDecision | None:
        if not self.enabled:
            self.last_reason = "marker_hunt_disabled"
            self.last_mode = "disabled"
            return None
        if getattr(aruco_memory, "complete", False):
            self.last_reason = "marker_hunt_not_needed_all_confirmed"
            self.last_mode = "complete"
            return None

        expected = self.expected_count(aruco_memory)
        known_count = self.known_marker_count(front_cue_manager, aruco_memory)
        records = self._records(front_cue_manager, aruco_memory)
        self.last_known_count = known_count
        self.last_candidate_count = len(records)

        use_global_hunt = bool(expected > 0 and known_count >= expected and self.global_hunt_when_known_count_reaches_expected)
        use_priority_hunt = bool(self.start_with_any_prediction and records)
        if not (use_global_hunt or use_priority_hunt):
            self.last_reason = f"marker_hunt_no_target;known={known_count}/{expected or '?'}"
            self.last_mode = "idle"
            return None

        forbidden = set(forbidden_nodes or set())
        target = self._select_target(
            current_key,
            pose,
            route_planner,
            records,
            use_global_hunt=use_global_hunt,
            forbidden_nodes=forbidden,
        )
        if target is None:
            self.last_reason = f"marker_hunt_no_reachable_prediction;known={known_count}/{expected or '?'}"
            self.last_mode = "no_reachable_target"
            return None

        target_key = str(getattr(target, "best_node_key", "") or "")
        target_id = int(getattr(target, "marker_id", -1))
        decision = route_planner.make_decision_to_node(
            current_key,
            target_key,
            pose,
            reason=(
                f"marker_hunt_a_star_id={target_id};"
                f"mode={'global_known_all' if use_global_hunt else 'priority_seen'};"
                f"known={known_count}/{expected or '?'};"
                f"conf={float(getattr(target, 'confidence', 0.0)):.2f}"
            ),
            forbidden_nodes=forbidden,
        )

        if decision.action != "GO":
            self.last_reason = decision.reason
            self.last_mode = "target_reached_or_no_path"
            return None

        active_rel_set = set(active_rel or [])
        if self.require_next_dir_active and decision.relative_dir not in active_rel_set:
            self.last_reason = (
                f"marker_hunt_next_dir_not_visible;need={decision.relative_dir};"
                f"active={sorted(active_rel_set)};target={target_key}"
            )
            self.last_mode = "blocked_by_perception"
            return None

        self.active_target_marker_id = target_id
        self.active_target_node_key = target_key
        self.last_mode = "global_known_all" if use_global_hunt else "priority_seen"
        self.last_reason = (
            f"marker_hunt_to_id={target_id}@{target_key};"
            f"next={decision.next_node_key};mode={self.last_mode};known={known_count}/{expected or '?'}"
        )
        return decision

    def status_text(self) -> str:
        if not self.enabled:
            return "marker_hunt: disabled"
        target = "none"
        if self.active_target_marker_id is not None and self.active_target_node_key:
            target = f"id={self.active_target_marker_id}@{self.active_target_node_key}"
        return (
            f"marker_hunt: mode={self.last_mode} target={target} "
            f"known={self.last_known_count} candidates={self.last_candidate_count} reason={self.last_reason}"
        )


class ObservationAwareExploreMission:
    """Phase-1 fallback search that replaces DFS after marker-hunt fails.

    It uses the predefined rectangular grid plus NodeScanMission's semantic map:
    - negative_node_keys are not selected as exploration goals;
    - already registered/visited topology nodes are not selected as goals;
    - strict routing first avoids negative and visited nodes as pass-through;
    - if strict routing is impossible, escape routing may pass through them only
      to reach the nearest unvisited, non-negative grid node.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.search_cfg = cfg.get("phase1_search", {}) or {}
        self.enabled = bool(self.search_cfg.get("enabled", True))
        self.avoid_negative_goals = bool(self.search_cfg.get("avoid_negative_goals", True))
        self.avoid_visited_goals = bool(self.search_cfg.get("avoid_visited_goals", True))
        self.avoid_negative_pass_through = bool(self.search_cfg.get("avoid_negative_pass_through", True))
        self.avoid_visited_pass_through = bool(self.search_cfg.get("avoid_visited_pass_through", True))
        self.allow_escape_pass_through = bool(self.search_cfg.get("allow_escape_pass_through", True))
        self.require_next_dir_active = bool(self.search_cfg.get("require_next_dir_active", True))
        self.prefer_unobserved_targets = bool(self.search_cfg.get("prefer_unobserved_targets", True))
        self.include_entry_node_as_target = bool(self.search_cfg.get("include_entry_node_as_target", False))

        # Information-gain target scoring.
        # Instead of choosing only the nearest unvisited/non-negative node, rank
        # candidates by travel cost minus the amount of unknown area they can
        # expose.  Positive ArUco predictions strongly attract the search, while
        # negative/visited pass-through is penalized, especially in escape mode.
        self.use_information_gain_scoring = bool(self.search_cfg.get("use_information_gain_scoring", True))
        self.distance_cost_weight = float(self.search_cfg.get("distance_cost_weight", 1.0))
        self.turn_count_penalty = float(self.search_cfg.get("turn_count_penalty", 0.15))
        self.unknown_neighbor_bonus = float(self.search_cfg.get("unknown_neighbor_bonus", 0.80))
        self.positive_prediction_bonus = float(self.search_cfg.get("positive_prediction_bonus", 4.0))
        self.observed_target_penalty = float(self.search_cfg.get("observed_target_penalty", 0.30))
        self.negative_pass_through_penalty = float(self.search_cfg.get("negative_pass_through_penalty", 2.0))
        self.visited_pass_through_penalty = float(self.search_cfg.get("visited_pass_through_penalty", 0.60))
        self.info_gain_neighbor_radius = max(0, int(self.search_cfg.get("info_gain_neighbor_radius", 1)))
        self.info_gain_include_target = bool(self.search_cfg.get("info_gain_include_target", True))

        self.last_reason = "not_started"
        self.last_mode = "idle"
        self.last_target_key = ""
        self.last_candidate_count = 0

    def _all_grid_node_keys(self, route_planner: GridRoutePlanner) -> list[str]:
        topo = getattr(route_planner, "map", None)
        if topo is None:
            return []
        out: list[str] = []
        for gx in list(getattr(topo, "grid_xs", []) or []):
            for gy in list(getattr(topo, "grid_ys", []) or []):
                try:
                    key = topo.key_from_xy(float(gx), float(gy))
                except Exception:
                    key = f"N:{float(gx):.2f},{float(gy):.2f}"
                if key not in out:
                    out.append(key)
        if self.include_entry_node_as_target:
            entry_key = ""
            try:
                entry_key = route_planner.entry_node_key()
            except Exception:
                entry_key = ""
            if entry_key and entry_key not in out:
                out.append(entry_key)
        return out

    def _confirmed_marker_node_keys(self, aruco_memory=None) -> set[str]:
        records = getattr(aruco_memory, "records", {}) if aruco_memory is not None else {}
        out: set[str] = set()
        for rec in getattr(records, "values", lambda: [])():
            key = str(getattr(rec, "node_key", "") or "")
            if key:
                out.add(key)
        return out

    def _candidate_targets(
        self,
        current_key: str,
        planner: DirectionPlanner,
        route_planner: GridRoutePlanner,
        node_scan_mission: NodeScanMission,
        aruco_memory=None,
    ) -> list[str]:
        all_keys = self._all_grid_node_keys(route_planner)
        known = set(getattr(planner.map, "nodes", {}).keys())
        negative = set(getattr(node_scan_mission, "negative_node_keys", set()) or set())
        positive = set(getattr(node_scan_mission, "positive_node_keys", set()) or set())
        confirmed = self._confirmed_marker_node_keys(aruco_memory)

        # Positive or confirmed evidence always overrides a stale negative label.
        negative = negative - positive - confirmed

        out: list[str] = []
        for key in all_keys:
            if not key or key == current_key:
                continue
            if self.avoid_visited_goals and key in known:
                continue
            if self.avoid_negative_goals and key in negative:
                continue
            if key in confirmed:
                # Already found marker nodes are Phase-2 targets, not Phase-1 exploration goals.
                continue
            out.append(key)
        self.last_candidate_count = len(out)
        return out

    def forbidden_nodes_for_marker_route(
        self,
        current_key: str,
        target_key: str = "",
        planner: DirectionPlanner | None = None,
        node_scan_mission: NodeScanMission | None = None,
        aruco_memory=None,
    ) -> set[str]:
        """Nodes to avoid while routing to a predicted marker target."""
        forbidden: set[str] = set()
        if node_scan_mission is not None and self.avoid_negative_pass_through:
            positive = set(getattr(node_scan_mission, "positive_node_keys", set()) or set())
            negative = set(getattr(node_scan_mission, "negative_node_keys", set()) or set())
            confirmed = self._confirmed_marker_node_keys(aruco_memory)
            forbidden |= (negative - positive - confirmed)
        if planner is not None and self.avoid_visited_pass_through:
            forbidden |= set(getattr(planner.map, "nodes", {}).keys())
        forbidden.discard(current_key)
        if target_key:
            forbidden.discard(target_key)
        return forbidden

    def _make_decision_for_target(
        self,
        *,
        current_key: str,
        target_key: str,
        pose: Pose2D,
        active_rel,
        route_planner: GridRoutePlanner,
        forbidden_nodes: set[str],
        reason: str,
    ) -> PlannerDecision | None:
        decision = route_planner.make_decision_to_node(
            current_key,
            target_key,
            pose,
            reason=reason,
            forbidden_nodes=forbidden_nodes,
        )
        if decision.action != "GO":
            return None
        if self.require_next_dir_active and decision.relative_dir not in set(active_rel or []):
            return None
        return decision

    def _node_xy(self, node_key: str, route_planner: GridRoutePlanner) -> tuple[float, float] | None:
        try:
            return route_planner._parse_node_key_xy(str(node_key))
        except Exception:
            return None

    def _neighbor_keys_within_radius(
        self,
        target_key: str,
        route_planner: GridRoutePlanner,
        radius: int,
    ) -> set[str]:
        """Return grid nodes around ``target_key`` for information-gain scoring."""
        topo = getattr(route_planner, "map", None)
        xy = self._node_xy(target_key, route_planner)
        if topo is None or xy is None:
            return set()

        radius = max(0, int(radius))
        x0, y0 = xy
        dx = float(getattr(topo, "grid_dx", 1.0))
        dy = float(getattr(topo, "grid_dy", 1.0))
        out: set[str] = set()

        if self.info_gain_include_target:
            out.add(str(target_key))

        for ix in range(-radius, radius + 1):
            for iy in range(-radius, radius + 1):
                if ix == 0 and iy == 0:
                    continue
                # Use a square neighborhood.  For radius=1 this gives the 8
                # surrounding nodes, which approximates how useful a centered
                # scan at the target will be.
                x = x0 + ix * dx
                y = y0 + iy * dy
                try:
                    if topo.xy_is_outside_grid(x, y, margin=topo.grid_snap_tolerance_m * 0.2):
                        continue
                    key = topo.key_from_xy(x, y)
                except Exception:
                    key = f"N:{x:.2f},{y:.2f}"
                if key:
                    out.add(key)
        return out

    def _information_gain_counts(
        self,
        target_key: str,
        route_planner: GridRoutePlanner,
        planner: DirectionPlanner | None,
        node_scan_mission: NodeScanMission,
        aruco_memory=None,
    ) -> tuple[int, int]:
        """Return (unknown_count, positive_count) around a candidate target."""
        known = set(getattr(getattr(planner, "map", None), "nodes", {}).keys()) if planner is not None else set()
        observed = set(getattr(node_scan_mission, "observed_node_keys", set()) or set())
        positive = set(getattr(node_scan_mission, "positive_node_keys", set()) or set())
        confirmed = self._confirmed_marker_node_keys(aruco_memory)
        negative = set(getattr(node_scan_mission, "negative_node_keys", set()) or set()) - positive - confirmed

        neighborhood = self._neighbor_keys_within_radius(
            target_key,
            route_planner,
            self.info_gain_neighbor_radius,
        )
        unknown_count = 0
        positive_count = 0
        for key in neighborhood:
            if key in confirmed:
                continue
            if key in positive:
                positive_count += 1
                continue
            if key in known or key in observed or key in negative:
                continue
            unknown_count += 1
        return unknown_count, positive_count

    def _path_turn_count(self, route_planner: GridRoutePlanner, path: list[str], start_global_dir: str = "") -> int:
        if hasattr(route_planner, "_count_turns_in_path"):
            try:
                return int(route_planner._count_turns_in_path(path, start_global_dir=start_global_dir))
            except Exception:
                pass
        if len(path) < 2:
            return 0
        turns = 0
        prev = str(start_global_dir or "").upper()
        for a, b in zip(path, path[1:]):
            try:
                g = route_planner.global_dir_between_nodes(a, b)
            except Exception:
                g = ""
            if prev and g and g != prev:
                turns += 1
            if g:
                prev = g
        return turns

    def _pass_through_counts(
        self,
        path: list[str],
        known_nodes: set[str],
        negative_nodes: set[str],
    ) -> tuple[int, int]:
        """Count negative/visited intermediate nodes, excluding start and goal."""
        if len(path) <= 2:
            return 0, 0
        mids = list(path[1:-1])
        neg_count = sum(1 for key in mids if key in negative_nodes)
        visited_count = sum(1 for key in mids if key in known_nodes)
        return neg_count, visited_count

    def _ranked_targets(
        self,
        current_key: str,
        pose: Pose2D,
        route_planner: GridRoutePlanner,
        node_scan_mission: NodeScanMission,
        candidates: list[str],
        forbidden_nodes: set[str],
        planner: DirectionPlanner | None = None,
        aruco_memory=None,
    ) -> list[tuple[float, float, int, int, str, str]]:
        """Rank Phase-1 targets by information-gain aware score.

        Lower score is better:
            score = distance cost
                    + turn penalty
                    + negative/visited pass-through penalties
                    + observed-target penalty
                    - unknown-neighborhood bonus
                    - positive-prediction bonus

        With ``use_information_gain_scoring=False`` this falls back to the old
        nearest-target behavior.
        """
        try:
            from .map_graph import yaw_to_global_dir
            start_dir = yaw_to_global_dir(pose.yaw)
        except Exception:
            start_dir = ""

        observed = set(getattr(node_scan_mission, "observed_node_keys", set()) or set())
        positive = set(getattr(node_scan_mission, "positive_node_keys", set()) or set())
        confirmed = self._confirmed_marker_node_keys(aruco_memory)
        negative = set(getattr(node_scan_mission, "negative_node_keys", set()) or set()) - positive - confirmed
        known = set(getattr(getattr(planner, "map", None), "nodes", {}).keys()) if planner is not None else set()

        ranked: list[tuple[float, float, int, int, str, str]] = []
        for target in candidates:
            path = route_planner.shortest_path(
                current_key,
                target,
                forbidden_nodes=forbidden_nodes,
                start_global_dir=start_dir,
            )
            if len(path) < 2:
                continue
            try:
                path_cost = float(route_planner.path_cost(path, start_global_dir=start_dir))
            except Exception:
                path_cost = float(len(path) - 1)
            hops = max(0, len(path) - 1)
            turns = self._path_turn_count(route_planner, path, start_global_dir=start_dir)
            neg_pass, visited_pass = self._pass_through_counts(path, known, negative)
            observed_penalty = 1 if (self.prefer_unobserved_targets and target in observed) else 0

            if self.use_information_gain_scoring:
                unknown_count, positive_count = self._information_gain_counts(
                    target,
                    route_planner,
                    planner,
                    node_scan_mission,
                    aruco_memory=aruco_memory,
                )
                score = 0.0
                score += self.distance_cost_weight * path_cost
                score += self.turn_count_penalty * turns
                score += self.negative_pass_through_penalty * neg_pass
                score += self.visited_pass_through_penalty * visited_pass
                score += self.observed_target_penalty * observed_penalty
                score -= self.unknown_neighbor_bonus * unknown_count
                score -= self.positive_prediction_bonus * positive_count
                meta = (
                    f"ig={unknown_count};pos={positive_count};"
                    f"neg_pass={neg_pass};vis_pass={visited_pass};turns={turns};cost={path_cost:.2f};score={score:.2f}"
                )
            else:
                score = path_cost + observed_penalty
                meta = f"legacy_cost={path_cost:.2f};observed_penalty={observed_penalty}"

            ranked.append((float(score), path_cost, hops, observed_penalty, str(target), meta))

        ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
        return ranked

    def make_decision(
        self,
        current_key: str,
        pose: Pose2D,
        active_rel,
        planner: DirectionPlanner,
        route_planner: GridRoutePlanner,
        node_scan_mission: NodeScanMission,
        aruco_memory=None,
    ) -> PlannerDecision | None:
        if not self.enabled:
            self.last_mode = "disabled"
            self.last_reason = "phase1_search_disabled"
            return None
        if getattr(aruco_memory, "complete", False):
            self.last_mode = "complete"
            self.last_reason = "phase1_search_not_needed_all_confirmed"
            return None

        candidates = self._candidate_targets(
            current_key,
            planner,
            route_planner,
            node_scan_mission,
            aruco_memory=aruco_memory,
        )
        if not candidates:
            self.last_mode = "no_candidate"
            self.last_target_key = ""
            self.last_reason = "phase1_no_unvisited_nonnegative_target"
            return None

        known = set(getattr(planner.map, "nodes", {}).keys())
        positive = set(getattr(node_scan_mission, "positive_node_keys", set()) or set())
        negative = set(getattr(node_scan_mission, "negative_node_keys", set()) or set()) - positive - self._confirmed_marker_node_keys(aruco_memory)

        strict_forbidden: set[str] = set()
        if self.avoid_negative_pass_through:
            strict_forbidden |= negative
        if self.avoid_visited_pass_through:
            strict_forbidden |= known
        strict_forbidden.discard(current_key)

        # First: strict route.  Do not use negative or already visited nodes as
        # pass-through if an unseen, non-negative target is reachable cleanly.
        for score, _path_cost, _hops, _obs_rank, target, meta in self._ranked_targets(
            current_key,
            pose,
            route_planner,
            node_scan_mission,
            candidates,
            strict_forbidden,
            planner=planner,
            aruco_memory=aruco_memory,
        ):
            decision = self._make_decision_for_target(
                current_key=current_key,
                target_key=target,
                pose=pose,
                active_rel=active_rel,
                route_planner=route_planner,
                forbidden_nodes=strict_forbidden,
                reason=f"phase1_info_gain_strict;target={target};{meta}",
            )
            if decision is not None:
                self.last_mode = "strict"
                self.last_target_key = target
                self.last_reason = (
                    f"phase1_strict_info_gain;target={target};score={score:.2f};"
                    f"candidates={len(candidates)};{meta}"
                )
                return decision

        # Second: escape route.  If nearby nodes are all checked-negative or
        # visited, allow pass-through only to reach the closest unvisited,
        # non-negative target.  Negative/visited nodes are still not goals.
        if self.allow_escape_pass_through:
            relaxed_forbidden: set[str] = set()
            for score, _path_cost, _hops, _obs_rank, target, meta in self._ranked_targets(
                current_key,
                pose,
                route_planner,
                node_scan_mission,
                candidates,
                relaxed_forbidden,
                planner=planner,
                aruco_memory=aruco_memory,
            ):
                decision = self._make_decision_for_target(
                    current_key=current_key,
                    target_key=target,
                    pose=pose,
                    active_rel=active_rel,
                    route_planner=route_planner,
                    forbidden_nodes=relaxed_forbidden,
                    reason=f"phase1_info_gain_escape;target={target};{meta}",
                )
                if decision is not None:
                    self.last_mode = "escape"
                    self.last_target_key = target
                    self.last_reason = (
                        f"phase1_escape_info_gain;target={target};score={score:.2f};"
                        f"candidates={len(candidates)};{meta}"
                    )
                    return decision

        self.last_mode = "blocked"
        self.last_target_key = ""
        self.last_reason = f"phase1_no_reachable_unvisited_nonnegative_target;candidates={len(candidates)}"
        return None

    def status_text(self) -> str:
        if not self.enabled:
            return "phase1_search: disabled"
        return (
            f"phase1_search: mode={self.last_mode} target={self.last_target_key or 'none'} "
            f"candidates={self.last_candidate_count} reason={self.last_reason}"
        )


def _return_home_enabled(cfg) -> bool:
    return bool(cfg.get("return_home", {}).get("enabled", True))


def _front_aruco_enabled(cfg) -> bool:
    return bool((cfg.get("front_aruco", {}) or {}).get("enabled", False))


def make_front_aruco_detection_cfg(cfg):
    """Build a temporary config for front-camera ArUco detection only.

    detect_aruco() reads cfg["aruco"].  To avoid changing the detector API,
    this helper maps cfg["front_aruco"] into an aruco-like section.  The result
    must never be passed to ArucoMarkerMemory.update(); front-camera detections
    are preview-only in Step 2.
    """
    base_aruco = dict(cfg.get("aruco", {}) or {})
    front_aruco = dict(cfg.get("front_aruco", {}) or {})
    base_aruco.update(front_aruco)
    base_aruco["enabled"] = bool(front_aruco.get("enabled", False))

    detector_cfg = dict(cfg)
    detector_cfg["aruco"] = base_aruco
    return detector_cfg


def _front_aruco_log_text(result, front_cue_manager=None) -> str:
    if result is None:
        base = "front_aruco=inactive"
    else:
        observations = list(getattr(result, "observations", []) or [])
        if observations:
            ids = ",".join(str(getattr(obs, "marker_id", "?")) for obs in observations[:5])
            if len(observations) > 5:
                ids += ",..."
            base = f"front_aruco=found ids=[{ids}] n={len(observations)}"
        else:
            base = f"front_aruco=none reason={getattr(result, 'reason', '')}"
    if front_cue_manager is not None:
        return base + " " + front_cue_manager.status_text()
    return base

def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())
    dt = timestep / 1000.0

    camera_name = cfg["camera"]["down_camera_name"]
    down_camera = enable_camera(robot, camera_name, timestep)

    front_camera = None
    front_camera_name = cfg["camera"].get("front_camera_name", "front_camera")
    if bool(cfg["camera"].get("front_camera_enabled", True)):
        front_camera = enable_camera(robot, front_camera_name, timestep)

    motion = KinematicRobotMotion(robot, fixed_z=float(cfg["control"]["fixed_z"]))
    debug = DebugView(cfg)
    planner = DirectionPlanner(cfg)
    # Phase 2 planner: after all ArUco markers are found, ignore the DFS route
    # and plan on the known rectangular grid from world.yaml.
    marker_return_planner = GridRoutePlanner(cfg, planner.map)
    aruco_memory = ArucoMarkerMemory(cfg)
    revisit_mission = MarkerRevisitMission(cfg)
    marker_hunt_mission = MarkerHuntMission(cfg)
    node_scan_mission = NodeScanMission(cfg)
    phase1_explore_mission = ObservationAwareExploreMission(cfg)
    front_aruco_detection_cfg = make_front_aruco_detection_cfg(cfg)
    front_cue_manager = FrontArucoCueManager(cfg)
    # Share scan-derived map labels with the debug view through the existing
    # front_cue_manager handle.  These are not confirmed ArUco records.
    front_cue_manager.negative_node_keys = node_scan_mission.negative_node_keys
    front_cue_manager.observed_node_keys = node_scan_mission.observed_node_keys
    front_cue_manager.positive_node_keys = node_scan_mission.positive_node_keys

    node = _node_cfg(cfg)
    hold_required = int(node.get("hold_center_frames", 6))
    centered_count = 0
    state = STATE_FOLLOW_LINE

    active_decision = PlannerDecision(action="STOP", reason="not_started")
    leave_start_pose: Pose2D | None = None
    backtrack_target: Pose2D | None = None
    planner_info = {"decision": "none"}
    initial_home_pose = motion.get_pose()
    return_home_target: Pose2D | None = None

    print("[INFO] Line tracker controller started.")
    print(f"[INFO] config_path={cfg['_meta']['config_path']}")
    print(f"[INFO] down_camera={camera_name}, timestep={timestep} ms, dt={dt:.3f}s")
    if front_camera is not None:
        print(f"[INFO] front_camera={front_camera_name} enabled for front-down preview + prediction only.")
    print(
        "[INFO] Current scope: ArUco marker mission with observation-aware Phase-1 search, "
        "down_camera control + front_camera ArUco preview/prediction."
    )
    print(
        "[INFO] planner: "
        f"enabled={planner.enabled}, priority={planner.priority}, "
        f"rearm={planner.node_rearm_distance_m:.2f} m, "
        f"map={planner.map.save_path}"
    )
    print("[INFO] v2 fixes: always TURN_TO_DIRECTION; LEAVE_NODE uses global direction + cross-track lock.")
    print("[INFO] debug: pseudo odometry map enabled inside debug_view.")
    print("[INFO] v6 fixes: anti-revisit node filter; entry-node reentry blocked during exploration.")
    print("[INFO] v9: DFS fallback removed from Phase 1; negative/visited nodes are avoided as exploration goals.")
    print("[INFO] v8: split planners: DFS exploration planner + predefined-grid marker return planner.")
    print(f"[INFO] marker_return: enabled={marker_return_planner.enabled}, entry_node={marker_return_planner.entry_node_key()}")
    print(
        "[INFO] marker_hunt: "
        f"enabled={marker_hunt_mission.enabled}, "
        f"min_conf={marker_hunt_mission.min_confidence:.2f}, "
        f"require_next_dir_active={marker_hunt_mission.require_next_dir_active}, "
        "policy=A* to predicted marker nodes before all markers are confirmed"
    )
    print(
        "[INFO] node_scan: "
        f"enabled={node_scan_mission.enabled}, "
        f"directions={node_scan_mission.directions}, "
        f"hold_frames={node_scan_mission.hold_frames_per_direction}, "
        f"once_per_node={node_scan_mission.once_per_node}"
    )
    print(
        "[INFO] phase1_search: "
        f"enabled={phase1_explore_mission.enabled}, "
        f"avoid_negative_goals={phase1_explore_mission.avoid_negative_goals}, "
        f"avoid_visited_goals={phase1_explore_mission.avoid_visited_goals}, "
        f"escape_pass_through={phase1_explore_mission.allow_escape_pass_through}"
    )
    print(f"[INFO] aruco: enabled={aruco_memory.enabled}, expected_count={aruco_memory.expected_count}")
    print(
        "[INFO] front_aruco: "
        f"enabled={_front_aruco_enabled(cfg)}, "
        f"min_area_px={(cfg.get('front_aruco', {}) or {}).get('min_area_px', '?')}, "
        "preview_only=True"
    )
    print(
        "[INFO] front_cue: "
        f"enabled={front_cue_manager.enabled}, "
        f"stable_frames={front_cue_manager.stable_frames}, "
        f"stale_frames={front_cue_manager.stale_frames}, "
        f"max_prediction_steps={front_cue_manager.max_prediction_steps}, "
        f"pose_estimation={getattr(front_cue_manager, 'pose_enabled', False)}, "
        f"prediction_commit={'node_centered_only' if getattr(front_cue_manager, 'node_only_prediction', False) else 'realtime_node_snap'}, planner_bias=False"
    )

    last_log_time = time.time()
    frame_idx = 0

    try:
        while robot.step(timestep) != -1:
            bgr = read_processed_bgr(down_camera, cfg["camera"]["image_rotation"])
            if bgr is None:
                continue

            front_bgr = None
            front_aruco_detection = None
            if front_camera is not None:
                front_rotation = cfg["camera"].get("front_image_rotation", cfg["camera"]["image_rotation"])
                front_bgr = read_processed_bgr(front_camera, front_rotation)

            detection = detect_line(bgr, cfg)
            aruco_detection = detect_aruco(bgr, cfg)

            # Step 2: front-camera ArUco detection is preview-only.
            # It is intentionally disabled once the marker-revisit / A* phase starts.
            front_prediction_active = (
                front_bgr is not None
                and _front_aruco_enabled(cfg)
                and not aruco_memory.complete
                and not revisit_mission.started
            )
            if front_prediction_active:
                front_aruco_detection = detect_aruco(front_bgr, front_aruco_detection_cfg)
                front_cue_manager.attach_image_size_to_observations(front_aruco_detection, front_bgr.shape)
            pose_before = motion.get_pose()
            # Step 3.6: front-camera preview and prediction update.
            # Persistent predictions are updated in real time by default, but
            # every pose-based estimate is snapped to a predefined map/grid node
            # because actual ArUco markers exist on nodes.
            front_cue_manager.update(
                front_aruco_detection,
                pose_before,
                planner,
                frame_idx,
                already_found_ids=set(aruco_memory.records.keys()),
                active=front_prediction_active,
            )
            new_aruco_records = aruco_memory.update(aruco_detection, pose_before, planner, frame_idx, state)
            for rec in new_aruco_records:
                print(
                    "[ARUCO] "
                    f"new id={rec.marker_id} node={rec.node_key} "
                    f"seen={aruco_memory.found_count}/{aruco_memory.expected_count or '?'} "
                    f"pose=({rec.x:+.2f},{rec.y:+.2f},{rec.yaw:+.2f})"
                )
            forward = 0.0
            yaw_rate = 0.0

            if state == STATE_CENTER_NODE:
                if detection.node_found:
                    forward, yaw_rate, centered = compute_node_centering_command(detection, cfg)
                    pose = motion.step(forward, yaw_rate, dt)
                    if centered:
                        centered_count += 1
                    else:
                        centered_count = 0

                    if centered_count >= hold_required:
                        centered_node_key, active_rel = register_centered_node_only(planner, pose, detection)

                        # Optional legacy behavior: if explicitly configured,
                        # commit predictions only at a centered/registered node.
                        # Default Step 3.6 behavior is real-time prediction update
                        # inside front_cue_manager.update().
                        if getattr(front_cue_manager, "node_only_prediction", False):
                            committed_predictions = front_cue_manager.commit_node_predictions(
                                front_aruco_detection,
                                pose,
                                planner,
                                frame_idx,
                                node_key=centered_node_key,
                                already_found_ids=set(aruco_memory.records.keys()),
                            )
                            for pred in committed_predictions:
                                print(
                                    "[FRONT_PRED] "
                                    f"id={pred.marker_id} source_node={centered_node_key} "
                                    f"best={pred.best_node_key or '?'} "
                                    f"method={pred.prediction_method} "
                                    f"dist={pred.estimated_distance_m:.2f}m "
                                    f"world=({pred.estimated_world_x:+.2f},{pred.estimated_world_y:+.2f}) "
                                    f"conf={pred.confidence:.2f}"
                                )

                        # Re-bind any marker visible at the exact centered node to the current node key.
                        new_at_node = aruco_memory.update(aruco_detection, pose, planner, frame_idx, "CENTER_NODE_CONFIRMED")
                        for rec in new_at_node:
                            print(
                                "[ARUCO] "
                                f"new id={rec.marker_id} node={rec.node_key} "
                                f"seen={aruco_memory.found_count}/{aruco_memory.expected_count or '?'} "
                                f"pose=({rec.x:+.2f},{rec.y:+.2f},{rec.yaw:+.2f})"
                            )

                        marker_hunt_mission.on_centered_node(centered_node_key, aruco_memory)
                        node_scan_mission.refresh_positive_predictions(front_cue_manager, aruco_memory)

                        should_start_revisit = (
                            bool(cfg.get("aruco", {}).get("trigger_revisit_when_all_found", True))
                            and aruco_memory.complete
                            and revisit_mission.enabled
                            and not revisit_mission.started
                        )
                        if should_start_revisit:
                            # Stop DFS immediately and build a revisit list that contains
                            # ONLY ArUco marker nodes, not every DFS/topology node.
                            targets = build_reverse_marker_node_targets(aruco_memory, cfg)
                            revisit_mission.start(targets)
                            seq = " -> ".join(f"id={r.marker_id}@{r.node_key}" for r in targets)
                            print(f"[MISSION] All ArUco markers found. Reverse marker-node sequence: {seq}")

                        if (
                            not revisit_mission.started
                            and node_scan_mission.should_scan(
                                centered_node_key,
                                pose=pose,
                                active_rel=active_rel,
                                planner=planner,
                                aruco_memory=aruco_memory,
                                revisit_mission=revisit_mission,
                                route_planner=marker_return_planner,
                            )
                        ):
                            node_scan_mission.start(centered_node_key)
                            active_decision = PlannerDecision(
                                action="STOP",
                                current_node_key=centered_node_key,
                                reason="node_scan_started",
                            )
                        elif revisit_mission.started:
                            # Phase 2 uses the separate grid-return planner.
                            # It deliberately ignores the DFS stack and the visited topology edges.
                            # Ordinary grid nodes may be reused; non-target ArUco marker nodes are blocked.
                            current_target = revisit_mission.current()
                            if (not revisit_mission.completed) and revisit_mission.is_non_current_marker_node(centered_node_key):
                                target_key = getattr(current_target, "node_key", "") if current_target is not None else ""
                                active_decision = PlannerDecision(
                                    action="STOP",
                                    current_node_key=centered_node_key,
                                    next_node_key=target_key,
                                    reason=(
                                        "illegal_non_target_marker_node_pass_through;"
                                        f"hit={centered_node_key};target={target_key}"
                                    ),
                                )
                                print(
                                    "[MISSION][ERROR] Non-target marker-node reached: "
                                    f"hit={centered_node_key}, target={target_key}"
                                )
                            else:
                                arrived = revisit_mission.advance_if_current_node(centered_node_key)
                                for rec in arrived:
                                    print(f"[MISSION] revisited marker-node id={rec.marker_id} at node={centered_node_key}")

                                if not revisit_mission.completed:
                                    target = revisit_mission.current()
                                    forbidden_nodes = revisit_mission.forbidden_node_keys_for_route(
                                        start_key=centered_node_key,
                                        goal_key=target.node_key,
                                    )
                                    active_decision = marker_return_planner.make_decision_to_node(
                                        centered_node_key,
                                        target.node_key,
                                        pose,
                                        reason=f"marker_return_grid_id={target.marker_id}",
                                        forbidden_nodes=forbidden_nodes,
                                    )
                                    commit_decision_departure(planner, active_decision, mark_attempted=False)
                                else:
                                    entry_key = marker_return_planner.entry_node_key()
                                    use_grid_to_entry = bool((cfg.get("return_home", {}) or {}).get("use_grid_route_to_entry_node", True))
                                    if use_grid_to_entry and entry_key and centered_node_key != entry_key:
                                        forbidden_nodes = revisit_mission.forbidden_node_keys_for_route(
                                            start_key=centered_node_key,
                                            goal_key=entry_key,
                                        )
                                        active_decision = marker_return_planner.make_decision_to_node(
                                            centered_node_key,
                                            entry_key,
                                            pose,
                                            reason="marker_return_grid_to_entry",
                                            forbidden_nodes=forbidden_nodes,
                                        )
                                        commit_decision_departure(planner, active_decision, mark_attempted=False)
                                    else:
                                        active_decision = PlannerDecision(
                                            action="STOP",
                                            current_node_key=centered_node_key,
                                            next_node_key=entry_key or "HOME",
                                            reason="marker_revisit_complete",
                                        )
                        else:
                            # Phase 1: before all markers are confirmed, do not fall back
                            # to DFS.  First try A* routing toward a predicted marker.
                            # If there is no safe predicted target, route to the nearest
                            # unvisited, non-negative grid node using the observation map.
                            marker_forbidden = phase1_explore_mission.forbidden_nodes_for_marker_route(
                                centered_node_key,
                                planner=planner,
                                node_scan_mission=node_scan_mission,
                                aruco_memory=aruco_memory,
                            )
                            marker_hunt_decision = marker_hunt_mission.make_decision(
                                centered_node_key,
                                pose,
                                active_rel,
                                front_cue_manager,
                                aruco_memory,
                                marker_return_planner,
                                forbidden_nodes=marker_forbidden,
                            )
                            if marker_hunt_decision is not None:
                                active_decision = marker_hunt_decision
                                commit_decision_departure(planner, active_decision, mark_attempted=False)
                            else:
                                phase1_decision = phase1_explore_mission.make_decision(
                                    centered_node_key,
                                    pose,
                                    active_rel,
                                    planner,
                                    marker_return_planner,
                                    node_scan_mission,
                                    aruco_memory=aruco_memory,
                                )
                                if phase1_decision is not None:
                                    active_decision = phase1_decision
                                    commit_decision_departure(planner, active_decision, mark_attempted=False)
                                else:
                                    active_decision = PlannerDecision(
                                        action="STOP",
                                        current_node_key=centered_node_key,
                                        reason=phase1_explore_mission.last_reason,
                                    )

                        planner_info = {
                            "decision": active_decision.relative_dir,
                            "global": active_decision.global_dir,
                            "reason": active_decision.reason,
                            "node": active_decision.current_node_key,
                            "next": active_decision.next_node_key,
                            "aruco": aruco_memory.status_text(),
                            "revisit": revisit_mission.status_text(),
                            "marker_hunt": marker_hunt_mission.status_text(),
                            "node_scan": node_scan_mission.status_text(),
                            "phase1_search": phase1_explore_mission.status_text(),
                        }
                        print(
                            "[PLAN] "
                            f"node={active_decision.current_node_key} "
                            f"type={detection.node_type} dirs={list(detection.active_dirs)} "
                            f"decision={active_decision.relative_dir}/{active_decision.global_dir} "
                            f"reason={active_decision.reason} next={active_decision.next_node_key} "
                            f"{aruco_memory.status_text()} {revisit_mission.status_text()} "
                            f"{marker_hunt_mission.status_text()} "
                            f"{phase1_explore_mission.status_text()}"
                        )

                        if active_decision.action != "GO":
                            # node_scan_started is an intentional pause state, not a failed plan.
                            if active_decision.reason == "node_scan_started":
                                state = STATE_SCAN_NODE
                            else:
                                # Direct HOME movement is allowed only after the marker-return
                                # planner has already reached the grid-side entry node.  If the
                                # grid route itself fails, stop instead of falling back to the
                                # old DFS/visited-edge behavior.
                                can_direct_home_after_marker_return = (
                                    revisit_mission.started
                                    and revisit_mission.completed
                                    and _return_home_enabled(cfg)
                                    and (
                                        active_decision.reason == "marker_revisit_complete"
                                        or active_decision.reason.startswith("grid_route_already_at_target")
                                    )
                                )
                                if can_direct_home_after_marker_return:
                                    return_home_target = make_return_home_target(planner, initial_home_pose, motion, cfg)
                                    state = STATE_RETURN_HOME_TURN
                                    planner_info = {
                                        "decision": "return_home",
                                        "global": _global_dir_from_to(motion.get_pose(), return_home_target),
                                        "reason": "marker_return_grid_complete_return_home",
                                        "node": active_decision.current_node_key,
                                        "next": "HOME",
                                        "aruco": aruco_memory.status_text(),
                                        "revisit": revisit_mission.status_text(),
                                    }
                                elif False and active_decision.reason == "dfs_complete" and _return_home_enabled(cfg):
                                    return_home_target = make_return_home_target(planner, initial_home_pose, motion, cfg)
                                    state = STATE_RETURN_HOME_TURN
                                    planner_info = {
                                        "decision": "return_home",
                                        "global": _global_dir_from_to(motion.get_pose(), return_home_target),
                                        "reason": "dfs_complete_return_home",
                                        "node": active_decision.current_node_key,
                                        "next": "HOME",
                                        "aruco": aruco_memory.status_text(),
                                        "revisit": revisit_mission.status_text(),
                                    }
                                else:
                                    state = STATE_STOPPED_NO_PLAN
                        else:
                            # v2 fix #1: even if relative_dir == "front", force
                            # validation/realignment against the selected global yaw.
                            leave_start_pose = None
                            state = STATE_TURN_TO_DIRECTION
                        centered_count = 0
                # else:
                #     # While centering a node, do not fall back to normal line following.
                #     pose = motion.step(0.0, 0.0, dt)
                #     centered_count = 0

                else:
                    # CENTER_NODE 중 node를 놓친 경우:
                    # 라인이 아직 보이면 CENTER_NODE에 갇히지 말고 FOLLOW_LINE으로 복귀한다.
                    centered_count = 0

                    if detection.found:
                        forward, yaw_rate, state = compute_motion_command(detection, cfg)
                        pose = motion.step(forward, yaw_rate, dt)
                        planner_info = {
                            "decision": "resume_follow",
                            "global": active_decision.global_dir if active_decision else "",
                            "reason": "center_node_lost_but_line_found",
                            "node": active_decision.current_node_key if active_decision else "",
                            "next": active_decision.next_node_key if active_decision else "",
                        }
                    else:
                        state = STATE_LINE_LOST_STOP
                        forward = 0.0
                        yaw_rate = 0.0
                        pose = motion.step(0.0, 0.0, dt)
                        planner_info = {
                            "decision": "stop",
                            "global": "",
                            "reason": "center_node_lost_and_line_lost",
                            "node": active_decision.current_node_key if active_decision else "",
                            "next": active_decision.next_node_key if active_decision else "",
                        }

            elif state == STATE_SCAN_NODE:
                if not node_scan_mission.active:
                    # Defensive fallback: if scan state is entered without an active scan,
                    # return to CENTER_NODE so normal planning can run on the next frame.
                    pose = motion.step(0.0, 0.0, dt)
                    state = STATE_CENTER_NODE
                    centered_count = max(0, hold_required - 1)
                    planner_info = {
                        "decision": "node_scan",
                        "global": "",
                        "reason": "node_scan_inactive_return_to_center",
                        "node": planner.current_node_key,
                        "next": "",
                    }
                else:
                    scan_dir = node_scan_mission.current_global_dir()
                    target_yaw = global_to_yaw(scan_dir)
                    pose_now = motion.get_pose()
                    yaw_rate, aligned, yaw_err = compute_turn_command(pose_now.yaw, target_yaw, cfg)
                    if aligned:
                        yaw_rate = 0.0
                    pose = motion.step(0.0, yaw_rate, dt)

                    if aligned:
                        # When the current scan heading has been held long enough,
                        # commit a semantic observation for that corridor before
                        # advancing to the next scan direction.
                        will_complete_current_dir = (
                            node_scan_mission.hold_count + 1
                            >= node_scan_mission.hold_frames_per_direction
                        )
                        if will_complete_current_dir:
                            node_scan_mission.record_scan_observation(
                                node_scan_mission.node_key or planner.current_node_key,
                                scan_dir,
                                planner,
                                front_cue_manager=front_cue_manager,
                                aruco_memory=aruco_memory,
                            )
                        scan_done = node_scan_mission.on_aligned_frame()
                    else:
                        node_scan_mission.reset_hold()
                        scan_done = False

                    forward = 0.0
                    planner_info = {
                        "decision": "node_scan",
                        "global": scan_dir,
                        "reason": (
                            f"scan_dir={scan_dir};yaw_err={yaw_err:+.3f};"
                            f"aligned={aligned};{node_scan_mission.status_text()}"
                        ),
                        "node": node_scan_mission.node_key or planner.current_node_key,
                        "next": "",
                    }

                    if scan_done:
                        # Re-enter CENTER_NODE.  Since this node is now marked as scanned,
                        # the next centered confirmation will proceed to normal planning
                        # instead of starting another scan.
                        state = STATE_CENTER_NODE
                        centered_count = max(0, hold_required - 1)

            elif state == STATE_TURN_TO_DIRECTION:
                target_yaw = normalize_angle(active_decision.target_yaw)
                pose_now = motion.get_pose()
                yaw_rate, turned, yaw_err = compute_turn_command(pose_now.yaw, target_yaw, cfg)
                pose = motion.step(0.0, yaw_rate, dt)
                planner_info = {
                    "decision": active_decision.relative_dir,
                    "global": active_decision.global_dir,
                    "reason": active_decision.reason,
                    "yaw_err": f"{yaw_err:+.3f}",
                    "node": active_decision.current_node_key,
                    "next": active_decision.next_node_key,
                }
                if turned:
                    # Snap yaw and optionally snap x/y to the canonical centered node.
                    leave_start_pose = _prepare_leave_start_pose(motion, planner, active_decision, cfg)
                    pose = leave_start_pose
                    state = STATE_LEAVE_NODE

            elif state == STATE_LEAVE_NODE:
                planner_cfg = cfg.get("planner", {})
                leave_speed = float(planner_cfg.get("leave_speed_mps", 0.18))
                leave_distance = float(planner_cfg.get("leave_distance_m", 0.45))
                if leave_start_pose is None:
                    leave_start_pose = _prepare_leave_start_pose(motion, planner, active_decision, cfg)

                # v2 fix #2: leave along the selected global grid direction.
                # This locks cross-track coordinate and prevents diagonal drift.
                pose = motion.step_global_direction(
                    active_decision.global_dir,
                    leave_speed,
                    dt,
                    anchor_x=leave_start_pose.x,
                    anchor_y=leave_start_pose.y,
                    force_yaw=True,
                )
                dist = traveled_along_global(pose, leave_start_pose, active_decision.global_dir)
                forward = leave_speed
                yaw_rate = 0.0
                planner_info = {
                    "decision": active_decision.relative_dir,
                    "global": active_decision.global_dir,
                    "reason": f"leaving_global {dist:.2f}/{leave_distance:.2f}m",
                    "node": active_decision.current_node_key,
                    "next": active_decision.next_node_key,
                    "anchor": f"({leave_start_pose.x:+.2f},{leave_start_pose.y:+.2f})",
                }
                if dist >= leave_distance:
                    state = STATE_FOLLOW_LINE
                    leave_start_pose = None

            elif state == STATE_BACKTRACK_TO_LAST_NODE:
                recovery_cfg = cfg.get("recovery", {})
                if backtrack_target is None:
                    backtrack_target = make_backtrack_target(planner, active_decision, motion)

                if backtrack_target is None:
                    state = STATE_LINE_LOST_STOP
                    pose = motion.step(0.0, 0.0, dt)
                else:
                    pose, arrived = motion.move_towards_pose(
                        backtrack_target,
                        linear_speed_mps=float(recovery_cfg.get("backtrack_speed_mps", 0.20)),
                        max_yaw_rate_radps=float(recovery_cfg.get("backtrack_max_yaw_rate", 1.2)),
                        dt=dt,
                        position_tolerance_m=float(recovery_cfg.get("backtrack_position_tolerance_m", 0.035)),
                        yaw_tolerance_rad=float(recovery_cfg.get("backtrack_yaw_tolerance_rad", 0.05)),
                    )
                    forward = 0.0
                    yaw_rate = 0.0
                    planner_info = {
                        "decision": "backtrack",
                        "global": opposite_global_dir(active_decision.global_dir) if active_decision.global_dir else "",
                        "reason": "line_lost_return_to_last_node",
                        "node": active_decision.current_node_key,
                        "next": active_decision.next_node_key,
                    }
                    if arrived:
                        # Let the same node be accepted immediately, then re-run planner there.
                        planner.force_rearm_node_detection()
                        backtrack_target = None
                        leave_start_pose = None
                        state = STATE_FOLLOW_LINE

            elif state == STATE_RETURN_HOME_TURN:
                if return_home_target is None:
                    return_home_target = make_return_home_target(planner, initial_home_pose, motion, cfg)
                pose_now = motion.get_pose()
                yaw_rate, turned, yaw_err = compute_turn_command(pose_now.yaw, return_home_target.yaw, cfg)
                pose = motion.step(0.0, yaw_rate, dt)
                planner_info = {
                    "decision": "return_home",
                    "global": _global_dir_from_to(pose_now, return_home_target),
                    "reason": f"turn_home yaw_err={yaw_err:+.3f}",
                    "node": planner.current_node_key,
                    "next": "HOME",
                }
                if turned:
                    state = STATE_RETURN_HOME_MOVE

            elif state == STATE_RETURN_HOME_MOVE:
                if return_home_target is None:
                    return_home_target = make_return_home_target(planner, initial_home_pose, motion, cfg)
                rh = cfg.get("return_home", {})
                pose, arrived = motion.move_towards_pose(
                    return_home_target,
                    linear_speed_mps=float(rh.get("speed_mps", 0.20)),
                    max_yaw_rate_radps=float(rh.get("max_yaw_rate", 1.2)),
                    dt=dt,
                    position_tolerance_m=float(rh.get("position_tolerance_m", 0.035)),
                    yaw_tolerance_rad=float(rh.get("yaw_tolerance_rad", 0.05)),
                )
                forward = float(rh.get("speed_mps", 0.20))
                yaw_rate = 0.0
                dist_home = math.hypot(return_home_target.x - pose.x, return_home_target.y - pose.y)
                planner_info = {
                    "decision": "return_home",
                    "global": _global_dir_from_to(pose, return_home_target),
                    "reason": f"moving_home dist={dist_home:.2f}",
                    "node": planner.current_node_key,
                    "next": "HOME",
                }
                if arrived:
                    state = STATE_RETURN_HOME_DONE
                    planner_info["reason"] = "home_reached"

            elif state == STATE_RETURN_HOME_DONE:
                pose = motion.step(0.0, 0.0, dt)
                planner_info = {
                    "decision": "return_home",
                    "global": "",
                    "reason": "home_reached",
                    "node": planner.current_node_key,
                    "next": "HOME",
                }

            elif state == STATE_STOPPED_NO_PLAN:
                pose = motion.step(0.0, 0.0, dt)

            else:
                # # FOLLOW_LINE or LINE_LOST_STOP. If a node is visible and we are
                # # far enough from the last centered node, center it first.
                # if detection.node_found and planner.should_accept_node(pose_before):
                #     state = STATE_CENTER_NODE
                #     centered_count = 0
                #     forward, yaw_rate, centered = compute_node_centering_command(detection, cfg)
                #     pose = motion.step(forward, yaw_rate, dt)
                #     if centered:
                #         centered_count = 1

                node_accept_min_fwd = float(
                    _node_cfg(cfg).get("accept_forward_error_min", -0.10)
                )

                node_is_in_front_or_near_center = (
                    float(detection.node_forward_error) >= node_accept_min_fwd
                )

                candidate_node_key = _candidate_node_key_from_pose(planner, pose_before)
                can_accept_node_now = (
                    detection.node_found
                    and node_is_in_front_or_near_center
                    and planner.should_accept_node(pose_before)
                )
                pass_through_ok = False
                pass_through_reason = ""
                pass_through_next_key = ""
                if can_accept_node_now:
                    pass_through_ok, pass_through_reason, pass_through_next_key = _should_pass_through_node(
                        cfg=cfg,
                        candidate_node_key=candidate_node_key,
                        detection=detection,
                        pose=pose_before,
                        active_decision=active_decision,
                        route_planner=marker_return_planner,
                        node_scan_mission=node_scan_mission,
                        aruco_memory=aruco_memory,
                        revisit_mission=revisit_mission,
                        front_cue_manager=front_cue_manager,
                    )

                if can_accept_node_now and pass_through_ok:
                    registered_key = _record_pass_through_node(
                        planner=planner,
                        pose=pose_before,
                        detection=detection,
                        node_key=candidate_node_key,
                        global_dir=active_decision.global_dir,
                        active_decision=active_decision,
                        next_route_node=pass_through_next_key,
                        cfg=cfg,
                    )
                    # Do not stop/center/scan here.  This node is already marked
                    # no-ArUco and the current route continues straight through it.
                    if detection.found:
                        forward, yaw_rate, state = compute_motion_command(detection, cfg)
                        pose = motion.step(forward, yaw_rate, dt)
                    else:
                        forward = 0.0
                        yaw_rate = 0.0
                        state = STATE_FOLLOW_LINE
                        pose = motion.step(0.0, 0.0, dt)
                    planner_info = {
                        "decision": "pass_through",
                        "global": active_decision.global_dir,
                        "reason": pass_through_reason,
                        "node": registered_key,
                        "next": pass_through_next_key,
                        "aruco": aruco_memory.status_text(),
                        "revisit": revisit_mission.status_text(),
                        "marker_hunt": marker_hunt_mission.status_text(),
                        "node_scan": node_scan_mission.status_text(),
                        "phase1_search": phase1_explore_mission.status_text(),
                    }

                elif can_accept_node_now:
                    state = STATE_CENTER_NODE
                    centered_count = 0
                    forward, yaw_rate, centered = compute_node_centering_command(detection, cfg)
                    pose = motion.step(forward, yaw_rate, dt)
                    if centered:
                        centered_count = 1

                elif detection.found:
                    forward, yaw_rate, state = compute_motion_command(detection, cfg)
                    pose = motion.step(forward, yaw_rate, dt)
                else:
                    recovery_cfg = cfg.get("recovery", {})
                    can_backtrack = (
                        bool(recovery_cfg.get("backtrack_on_line_lost", True))
                        and active_decision.action == "GO"
                        and bool(active_decision.current_node_key)
                        and bool(active_decision.next_node_key)
                    )
                    if can_backtrack:
                        planner.mark_decision_failed(active_decision, reason="line_lost")
                        backtrack_target = make_backtrack_target(planner, active_decision, motion)
                        state = STATE_BACKTRACK_TO_LAST_NODE if backtrack_target is not None else STATE_LINE_LOST_STOP
                        planner_info = {
                            "decision": "backtrack",
                            "global": opposite_global_dir(active_decision.global_dir) if active_decision.global_dir else "",
                            "reason": "line_lost_mark_failed_edge",
                            "node": active_decision.current_node_key,
                            "next": active_decision.next_node_key,
                        }
                    else:
                        state = STATE_LINE_LOST_STOP
                    forward = 0.0
                    yaw_rate = 0.0
                    pose = motion.step(0.0, 0.0, dt)

            if isinstance(planner_info, dict):
                planner_info["front_cue"] = front_cue_manager.status_text()
                planner_info["marker_hunt"] = marker_hunt_mission.status_text()
                planner_info["node_scan"] = node_scan_mission.status_text()
                if front_cue_manager.best_cue is not None:
                    planner_info["front_cue_best"] = (
                        f"id={front_cue_manager.best_cue.marker_id};"
                        f"dir={front_cue_manager.best_cue.relative_dir}/{front_cue_manager.best_cue.global_dir};"
                        f"node={front_cue_manager.best_cue.best_node_key};"
                        f"method={getattr(front_cue_manager.best_cue, 'prediction_method', 'preview')};"
                        f"dist={getattr(front_cue_manager.best_cue, 'estimated_distance_m', 0.0):.2f}m"
                    )

            if bool(cfg.get("aruco", {}).get("draw_debug", True)):
                draw_aruco_observations(bgr, aruco_detection)
            if (
                front_bgr is not None
                and front_aruco_detection is not None
                and bool((cfg.get("front_aruco", {}) or {}).get("draw_debug", True))
            ):
                draw_aruco_observations(front_bgr, front_aruco_detection)
            keep_running = debug.update(
                bgr,
                detection,
                forward,
                yaw_rate,
                pose,
                state,
                planner_info=planner_info,
                planner=planner,
                aruco_memory=aruco_memory,
                revisit_mission=revisit_mission,
                front_bgr=front_bgr,
                front_aruco_detection=front_aruco_detection,
                front_cue_manager=front_cue_manager,
            )
            if not keep_running:
                print("[INFO] Quit requested from debug window.")
                break

            now = time.time()
            if now - last_log_time > 1.0:
                node_text = "none"
                if detection.node_center is not None:
                    nx, ny = detection.node_center
                    node_text = (
                        f"type={detection.node_type} center=({nx},{ny}) "
                        f"lat={detection.node_lateral_error:+.3f} "
                        f"fwd={detection.node_forward_error:+.3f} "
                        f"dirs={list(detection.active_dirs)} "
                        f"area={detection.node_area} "
                        f"reason={detection.node_reason}"
                    )
                print(
                    f"[LINE] frame={frame_idx} state={state} found={detection.found} "
                    f"err={detection.error:+.3f} area={detection.mask_area} "
                    f"node_found={detection.node_found} {node_text} "
                    f"plan={planner_info} "
                    f"v={forward:.2f} yaw_rate={yaw_rate:+.2f} "
                    f"pose=({pose.x:+.2f},{pose.y:+.2f},{pose.yaw:+.2f}) "
                    f"{aruco_memory.status_text()} {revisit_mission.status_text()} "
                    f"{_front_aruco_log_text(front_aruco_detection, front_cue_manager)} "
                    f"{marker_hunt_mission.status_text()} "
                    f"{node_scan_mission.status_text()} "
                    f"hold={centered_count}/{hold_required}"
                )
                last_log_time = now
            frame_idx += 1
    finally:
        debug.close()
        planner.map.save()
        print("[INFO] Line tracker controller stopped.")


if __name__ == "__main__":
    main()
