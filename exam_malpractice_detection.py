"""
=============================================================================
  EXAM MALPRACTICE DETECTION — COMPLETE LOCAL PIPELINE
  Run with:  python exam_malpractice_detection.py
=============================================================================
  Modes:
    1. Webcam (default) → set INPUT_SOURCE = 0
    2. Video file       → python exam_malpractice_detection.py video.mp4
  
  Keyboard Controls:
    q  → Quit
    s  → Save screenshot
    d  → Toggle debug overlay
    +  → Increase sensitivity (lower thresholds)
    -  → Decrease sensitivity (raise thresholds)
=============================================================================
"""

import cv2
import numpy as np
import json
import math
import sys
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CONFIGURATION — EDIT THESE                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

INPUT_SOURCE = 0  # 0 = webcam, or "video.mp4"

CONFIG = {
    # ── Models ──
    "person_model_path": "yolov8s.pt",      # Standard COCO person detector
    "cheat_model_path": "best.pt",           # Your custom cheating model
    "pose_model_path": "yolov8s-pose.pt",    # Pose keypoint estimator

    "output_video": "output_annotated.mp4",
    "output_report": "alert_report.json",

    # Detection
    "yolo_conf": 0.30,
    "yolo_iou": 0.45,
    "person_class_id": 0,

    # Temporal analysis — SHORTER window for faster response
    "window_seconds": 1.5,
    "fps": 30,

    # ──────────────────────────────────────────────────────────────────
    # THRESHOLDS — LOWERED for easier testing
    # Try looking down at your phone / desk for ~2 seconds to trigger
    # ──────────────────────────────────────────────────────────────────
    "downward_gaze_ratio_thresh": 0.25,    # 25% of window looking down
    "hand_below_desk_ratio_thresh": 0.20,  # 20% of window hand below hip
    "movement_variability_thresh": 8.0,    # Lower = more sensitive
    "head_turn_count_thresh": 4,           # 4 direction changes in window
    "head_pitch_angle_thresh": -10,        # Less negative = triggers easier
    "head_yaw_angle_thresh": 20,
}

# Show debug overlay by default (press 'd' to toggle)
SHOW_DEBUG = True


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  DATA STRUCTURES                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@dataclass
class FrameFeatures:
    frame_number: int = 0
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    hand_below_desk: bool = False
    looking_down: bool = False
    wrist_displacement: float = 0.0
    cheat_model_detected: bool = False


@dataclass
class StudentState:
    track_id: int = 0
    feature_buffer: deque = field(default_factory=lambda: deque(maxlen=90))
    alerts: List[dict] = field(default_factory=list)
    prev_wrist_pos: Optional[Tuple[float, float]] = None
    is_suspicious: bool = False
    current_reason: str = ""
    # Live stats for debug display
    live_head_pitch: float = 0.0
    live_head_yaw: float = 0.0
    live_hand_below: bool = False
    live_down_ratio: float = 0.0
    live_hand_ratio: float = 0.0
    live_head_turns: int = 0
    live_move_std: float = 0.0


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  POSE ESTIMATION (YOLOv8 Pose)                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

KP_NOSE = 0
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12


class PoseFeatureExtractor:
    def __init__(self):
        print(f"       Loading pose model: {CONFIG['pose_model_path']}")
        self.pose_model = YOLO(CONFIG["pose_model_path"])

    def extract_all(self, frame_bgr, tracked_persons, student_states, frame_number):
        results_map = {}
        pose_results = self.pose_model.predict(frame_bgr, conf=0.25, verbose=False)

        if not pose_results or pose_results[0].keypoints is None:
            for track_id, bbox in tracked_persons:
                state = student_states.get(track_id, StudentState())
                results_map[track_id] = (None, state.prev_wrist_pos)
            return results_map

        pose_boxes = pose_results[0].boxes.xyxy.cpu().numpy() if pose_results[0].boxes is not None else np.array([])
        all_keypoints = pose_results[0].keypoints.data.cpu().numpy()

        for track_id, bbox in tracked_persons:
            state = student_states.get(track_id, StudentState(track_id=track_id))
            prev_wrist = state.prev_wrist_pos

            best_idx = self._match_pose(bbox, pose_boxes)
            if best_idx is None or best_idx >= len(all_keypoints):
                results_map[track_id] = (None, prev_wrist)
                continue

            kps = all_keypoints[best_idx]
            nose = kps[KP_NOSE]
            l_ear, r_ear = kps[KP_LEFT_EAR], kps[KP_RIGHT_EAR]
            l_sh, r_sh = kps[KP_LEFT_SHOULDER], kps[KP_RIGHT_SHOULDER]
            l_wr, r_wr = kps[KP_LEFT_WRIST], kps[KP_RIGHT_WRIST]
            l_hp, r_hp = kps[KP_LEFT_HIP], kps[KP_RIGHT_HIP]

            if nose[2] < 0.25 or l_sh[2] < 0.15 or r_sh[2] < 0.15:
                results_map[track_id] = (None, prev_wrist)
                continue

            features = FrameFeatures(frame_number=frame_number)

            # ── Head pitch ──
            if l_ear[2] > 0.15 and r_ear[2] > 0.15:
                mid_ear_y = (l_ear[1] + r_ear[1]) / 2
                nose_drop = nose[1] - mid_ear_y
                ear_dist = max(abs(l_ear[0] - r_ear[0]), 1)
                features.head_pitch = -math.degrees(math.atan2(nose_drop / ear_dist, 1.0))
            else:
                mid_sh_y = (l_sh[1] + r_sh[1]) / 2
                sh_w = max(abs(l_sh[0] - r_sh[0]), 1)
                features.head_pitch = -math.degrees(math.atan2((nose[1] - mid_sh_y) / sh_w, 1.0))

            features.looking_down = features.head_pitch < CONFIG["head_pitch_angle_thresh"]

            # ── Head yaw ──
            mid_sh_x = (l_sh[0] + r_sh[0]) / 2
            sh_w = max(abs(l_sh[0] - r_sh[0]), 1)
            features.head_yaw = math.degrees(math.atan2(nose[0] - mid_sh_x, sh_w))

            # ── Hand below desk ──
            if l_wr[2] > 0.15 and r_wr[2] > 0.15 and l_hp[2] > 0.15 and r_hp[2] > 0.15:
                features.hand_below_desk = ((l_wr[1] + r_wr[1]) / 2) > ((l_hp[1] + r_hp[1]) / 2)
            elif l_wr[2] > 0.15 and l_hp[2] > 0.15:
                features.hand_below_desk = l_wr[1] > l_hp[1]
            elif r_wr[2] > 0.15 and r_hp[2] > 0.15:
                features.hand_below_desk = r_wr[1] > r_hp[1]

            # ── Wrist displacement ──
            new_wrist = prev_wrist
            if l_wr[2] > 0.15 or r_wr[2] > 0.15:
                wx = float(l_wr[0] if l_wr[2] > r_wr[2] else r_wr[0])
                wy = float(l_wr[1] if l_wr[2] > r_wr[2] else r_wr[1])
                new_wrist = (wx, wy)
                if prev_wrist is not None:
                    features.wrist_displacement = math.sqrt(
                        (wx - prev_wrist[0])**2 + (wy - prev_wrist[1])**2
                    )

            results_map[track_id] = (features, new_wrist)
        return results_map

    @staticmethod
    def _match_pose(track_bbox, pose_boxes):
        if len(pose_boxes) == 0:
            return None
        tx1, ty1, tx2, ty2 = track_bbox
        best_iou, best_idx = 0.0, None
        for i, pb in enumerate(pose_boxes):
            px1, py1, px2, py2 = pb[:4]
            ix1, iy1 = max(tx1, px1), max(ty1, py1)
            ix2, iy2 = min(tx2, px2), min(ty2, py2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = (ix2 - ix1) * (iy2 - iy1)
            union = (tx2 - tx1) * (ty2 - ty1) + (px2 - px1) * (py2 - py1) - inter
            iou = inter / union if union > 0 else 0
            if iou > best_iou:
                best_iou, best_idx = iou, i
        return best_idx if best_iou > 0.1 else None

    def close(self):
        pass


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TEMPORAL ANALYSIS                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class TemporalAnalyzer:
    def __init__(self, window_size: int):
        self.window_size = window_size

    def analyze(self, state: StudentState, fps: float) -> StudentState:
        buf = state.feature_buffer
        # Start analyzing after just 5 frames (very responsive)
        if len(buf) < 5:
            state.is_suspicious = False
            state.current_reason = ""
            return state

        recent = list(buf)[-self.window_size:]
        n = len(recent)

        down_count = sum(1 for f in recent if f.looking_down)
        down_ratio = down_count / n

        hand_count = sum(1 for f in recent if f.hand_below_desk)
        hand_ratio = hand_count / n

        displacements = [f.wrist_displacement for f in recent if f.wrist_displacement > 0]
        move_std = float(np.std(displacements)) if len(displacements) > 2 else 0.0

        head_turns = self._count_head_turns(recent)

        cheat_count = sum(1 for f in recent if f.cheat_model_detected)
        cheat_ratio = cheat_count / n

        # Store live stats for debug display
        state.live_down_ratio = down_ratio
        state.live_hand_ratio = hand_ratio
        state.live_head_turns = head_turns
        state.live_move_std = move_std

        reasons = []

        # Pattern A: Hidden device (looking down + hand below desk)
        if (down_ratio > CONFIG["downward_gaze_ratio_thresh"]
                and hand_ratio > CONFIG["hand_below_desk_ratio_thresh"]):
            reasons.append(
                f"Hidden device: down {down_ratio:.0%}, hand below {hand_ratio:.0%}"
            )

        # Pattern B: Excessive head turning
        if head_turns > CONFIG["head_turn_count_thresh"]:
            reasons.append(
                f"Head turning: {head_turns} changes in {n / fps:.1f}s"
            )

        # Pattern C: Unusual movement while looking down
        if down_ratio > 0.20 and move_std > CONFIG["movement_variability_thresh"]:
            reasons.append(
                f"Unusual movement ({move_std:.1f}px) + looking down ({down_ratio:.0%})"
            )

        # Pattern D: Just looking down for extended period
        if down_ratio > 0.60:
            reasons.append(
                f"Prolonged downward gaze: {down_ratio:.0%} of window"
            )

        # Pattern E: Custom cheat model detection
        if cheat_ratio > 0.25:
            reasons.append(
                f"Cheat model: {cheat_ratio:.0%} of frames"
            )

        state.is_suspicious = len(reasons) > 0
        state.current_reason = " | ".join(reasons)
        return state

    @staticmethod
    def _count_head_turns(features):
        turns = 0
        prev_sign = 0
        for f in features:
            sign = 1 if f.head_yaw > 5 else (-1 if f.head_yaw < -5 else 0)
            if sign != 0 and sign != prev_sign and prev_sign != 0:
                turns += 1
            if sign != 0:
                prev_sign = sign
        return turns


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  DRAWING                                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def draw_annotations(frame, bbox, track_id, is_suspicious, reason):
    x1, y1, x2, y2 = bbox
    GREEN = (0, 200, 0)
    RED = (0, 0, 255)
    YELLOW = (0, 255, 255)
    WHITE = (255, 255, 255)

    colour = RED if is_suspicious else GREEN
    thickness = 3 if is_suspicious else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)

    label = f"ID {track_id}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), colour, -1)
    cv2.putText(frame, label, (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)

    if is_suspicious and reason:
        # Background for text
        cv2.rectangle(frame, (x1, y2), (x2, y2 + 60), (0, 0, 0), -1)
        cv2.putText(frame, "!! SUSPICIOUS !!", (x1 + 5, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
        display = reason[:70] + "..." if len(reason) > 70 else reason
        cv2.putText(frame, display, (x1 + 5, y2 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, YELLOW, 1)

    return frame


def draw_debug_panel(frame, student_states, frame_num, fps, cheat_count):
    """Draw a detailed debug panel on the left side showing live feature values."""
    h, w = frame.shape[:2]

    # Semi-transparent background
    panel_w = 340
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    y = 25
    WHITE = (220, 220, 220)
    CYAN = (255, 255, 0)
    GREEN = (0, 255, 0)
    RED = (0, 0, 255)
    ORANGE = (0, 165, 255)
    GRAY = (130, 130, 130)

    def text(msg, color=WHITE, scale=0.5, thick=1):
        nonlocal y
        cv2.putText(frame, msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)
        y += 22

    def bar(label, value, thresh, max_val=1.0, invert=False):
        """Draw a visual bar showing value vs threshold."""
        nonlocal y
        bar_x = 10
        bar_w = panel_w - 20
        bar_h = 14

        # Label
        cv2.putText(frame, label, (bar_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GRAY, 1)
        y += 16

        # Background bar
        cv2.rectangle(frame, (bar_x, y), (bar_x + bar_w, y + bar_h), (40, 40, 40), -1)

        # Value bar
        fill = min(value / max_val, 1.0)
        triggered = value > thresh if not invert else value < thresh
        color = RED if triggered else GREEN
        cv2.rectangle(frame, (bar_x, y), (bar_x + int(bar_w * fill), y + bar_h), color, -1)

        # Threshold line
        thresh_x = bar_x + int(bar_w * (thresh / max_val))
        cv2.line(frame, (thresh_x, y - 2), (thresh_x, y + bar_h + 2), ORANGE, 2)

        # Value text
        val_text = f"{value:.0%}" if max_val == 1.0 else f"{value:.1f}"
        cv2.putText(frame, val_text, (bar_x + bar_w + 5, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, WHITE, 1)
        y += bar_h + 8

    # ── Header ──
    text("EXAM MALPRACTICE DETECTOR", CYAN, 0.55, 2)
    text(f"Frame: {frame_num}  |  Time: {frame_num/fps:.1f}s", GRAY)
    text(f"Cheat model hits: {cheat_count}", ORANGE)
    y += 5

    # ── Per-student debug info ──
    for sid, state in student_states.items():
        status_color = RED if state.is_suspicious else GREEN
        status_text = "SUSPICIOUS" if state.is_suspicious else "Normal"
        text(f"--- Student {sid}: {status_text} ---", status_color, 0.5, 2)

        # Live feature values
        text(f"  Head Pitch: {state.live_head_pitch:.1f}deg "
             f"{'(DOWN)' if state.live_head_pitch < CONFIG['head_pitch_angle_thresh'] else ''}", 
             RED if state.live_head_pitch < CONFIG["head_pitch_angle_thresh"] else WHITE)
        text(f"  Head Yaw:   {state.live_head_yaw:.1f}deg", WHITE)
        text(f"  Hand Below: {'YES' if state.live_hand_below else 'no'}", 
             RED if state.live_hand_below else WHITE)

        y += 3

        # Ratio bars (value vs threshold)
        bar("Down Gaze Ratio", state.live_down_ratio,
            CONFIG["downward_gaze_ratio_thresh"])
        bar("Hand Below Ratio", state.live_hand_ratio,
            CONFIG["hand_below_desk_ratio_thresh"])
        bar(f"Head Turns ({state.live_head_turns})", state.live_head_turns / 10.0,
            CONFIG["head_turn_count_thresh"] / 10.0)
        bar("Movement Var", state.live_move_std,
            CONFIG["movement_variability_thresh"], max_val=30.0)

        if state.is_suspicious:
            y += 3
            reason_lines = state.current_reason.split(" | ")
            for rl in reason_lines[:3]:
                text(f"  > {rl[:45]}", RED, 0.38)

        y += 10

    # ── Controls footer ──
    y = h - 50
    text("[q] Quit  [s] Screenshot  [d] Debug", GRAY, 0.4)
    text("[+] More sensitive  [-] Less sensitive", GRAY, 0.4)

    return frame


def draw_simple_dashboard(frame, student_states, frame_num, fps, cheat_count):
    """Simple top-right corner dashboard (when debug is OFF)."""
    h, w = frame.shape[:2]
    suspicious_ids = [sid for sid, s in student_states.items() if s.is_suspicious]
    dw, dh = 350, 90 + 22 * min(len(suspicious_ids), 3)
    dx, dy = w - dw - 10, 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (dx, dy), (dx + dw, dy + dh), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, f"Frame: {frame_num} | Time: {frame_num/fps:.1f}s",
                (dx+10, dy+22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
    cv2.putText(frame, f"Tracked: {len(student_states)} | Cheat hits: {cheat_count}",
                (dx+10, dy+44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
    cv2.putText(frame, "[d] debug | [q] quit | [+/-] sensitivity",
                (dx+10, dy+66), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150,150,150), 1)
    if suspicious_ids:
        ids = ", ".join(str(s) for s in suspicious_ids[:5])
        cv2.putText(frame, f"FLAGGED: [{ids}]",
                    (dx+10, dy+88), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
    return frame


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  HELPER                                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def check_cheat_overlap(person_bbox, cheat_boxes, threshold=0.15):
    tx1, ty1, tx2, ty2 = person_bbox
    for cb in cheat_boxes:
        cx1, cy1, cx2, cy2 = cb
        ix1, iy1 = max(tx1, cx1), max(ty1, cy1)
        ix2, iy2 = min(tx2, cx2), min(ty2, cy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inter = (ix2 - ix1) * (iy2 - iy1)
        pa = max((tx2 - tx1) * (ty2 - ty1), 1)
        if inter / pa > threshold:
            return True
    return False


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MAIN PIPELINE                                                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def run_pipeline(source=INPUT_SOURCE):
    global SHOW_DEBUG

    print("=" * 60)
    print("  EXAM MALPRACTICE DETECTION PIPELINE")
    print("=" * 60)
    print("  Controls:")
    print("    q = quit    s = screenshot    d = toggle debug")
    print("    + = more sensitive    - = less sensitive")
    print("=" * 60)

    # ── Load models ──
    print("\n[1/6] Loading person detector (yolov8s)...")
    person_model = YOLO(CONFIG["person_model_path"])

    print("[2/6] Loading cheat detector (best.pt)...")
    cheat_model = None
    if os.path.exists(CONFIG["cheat_model_path"]):
        cheat_model = YOLO(CONFIG["cheat_model_path"])
        print(f"       Loaded: {CONFIG['cheat_model_path']}")
    else:
        print("       WARNING: best.pt not found, skipping")

    print("[3/6] Initialising DeepSORT tracker...")
    tracker = DeepSort(max_age=30, n_init=2, max_cosine_distance=0.3, nn_budget=100)

    print("[4/6] Loading pose estimator...")
    pose_extractor = PoseFeatureExtractor()

    # ── Open source ──
    is_webcam = isinstance(source, int)
    print(f"[5/6] Opening: {'Webcam' if is_webcam else source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Could not open source")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    CONFIG["fps"] = fps
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    window_size = int(CONFIG["window_seconds"] * fps)

    print(f"       {w}x{h} @ {fps:.0f}fps | Window: {window_size} frames")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(CONFIG["output_video"], fourcc, fps, (w, h))

    student_states: Dict[int, StudentState] = {}
    temporal_analyzer = TemporalAnalyzer(window_size)
    all_alerts = []
    frame_num = 0
    screenshot_count = 0

    print("[6/6] Processing... (window opening)\n")
    print("  TIP: Look DOWN at your desk/phone for ~2 seconds to trigger detection!")
    print("  TIP: Turn your head left-right rapidly to trigger head-turn alert!\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1

        if not is_webcam and frame_num % 100 == 0:
            pct = frame_num / total_frames * 100 if total_frames > 0 else 0
            print(f"       Frame {frame_num}/{total_frames} ({pct:.1f}%)")

        # ── Step 1: Detect persons ──
        person_results = person_model.predict(
            frame, conf=CONFIG["yolo_conf"], iou=CONFIG["yolo_iou"],
            classes=[CONFIG["person_class_id"]], verbose=False,
        )

        detections = []
        if person_results and person_results[0].boxes is not None:
            for box in person_results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                detections.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))

        # ── Step 2: Cheat model ──
        cheat_boxes = []
        cheat_det_count = 0
        if cheat_model is not None:
            cheat_results = cheat_model.predict(frame, conf=0.25, verbose=False)
            if cheat_results and cheat_results[0].boxes is not None:
                for box in cheat_results[0].boxes:
                    cx1, cy1, cx2, cy2 = box.xyxy[0].cpu().numpy().astype(int)
                    cheat_boxes.append((cx1, cy1, cx2, cy2))
                    cheat_det_count += 1
                    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (0, 165, 255), 2)
                    cv2.putText(frame, f"CHEAT {float(box.conf[0]):.0%}",
                                (cx1, cy1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

        # ── Step 3: Track ──
        tracks = tracker.update_tracks(detections, frame=frame)

        tracked_persons = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            bbox = tuple(int(v) for v in track.to_ltrb())
            if track_id not in student_states:
                student_states[track_id] = StudentState(
                    track_id=track_id,
                    feature_buffer=deque(maxlen=window_size),
                )
            tracked_persons.append((track_id, bbox))

        # ── Step 4: Pose + features + analysis ──
        if tracked_persons:
            pose_results_map = pose_extractor.extract_all(
                frame, tracked_persons, student_states, frame_num
            )

            for track_id, bbox in tracked_persons:
                state = student_states[track_id]
                features, new_wrist = pose_results_map.get(
                    track_id, (None, state.prev_wrist_pos)
                )

                if features is not None:
                    features.cheat_model_detected = check_cheat_overlap(bbox, cheat_boxes)

                    # Update live debug values
                    state.live_head_pitch = features.head_pitch
                    state.live_head_yaw = features.head_yaw
                    state.live_hand_below = features.hand_below_desk

                    state.feature_buffer.append(features)
                    state.prev_wrist_pos = new_wrist
                    state = temporal_analyzer.analyze(state, fps)
                    student_states[track_id] = state

                    if state.is_suspicious and state.current_reason:
                        alert = {
                            "student_id": track_id,
                            "frame": frame_num,
                            "timestamp": round(frame_num / fps, 2),
                            "reason": state.current_reason,
                        }
                        if not state.alerts or state.alerts[-1]["reason"] != alert["reason"]:
                            state.alerts.append(alert)
                            all_alerts.append(alert)
                            print(f"  !! ALERT  Student {track_id} @ "
                                  f"{alert['timestamp']}s: {state.current_reason}")

                frame = draw_annotations(
                    frame, bbox, track_id, state.is_suspicious, state.current_reason
                )

        # ── Step 5: Overlay ──
        if SHOW_DEBUG:
            frame = draw_debug_panel(frame, student_states, frame_num, fps, cheat_det_count)
        else:
            frame = draw_simple_dashboard(frame, student_states, frame_num, fps, cheat_det_count)

        writer.write(frame)

        # ── Display + controls ──
        cv2.imshow("Exam Malpractice Detection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\n  Stopped by user.")
            break
        elif key == ord('s'):
            screenshot_count += 1
            ss = f"screenshot_{screenshot_count}.png"
            cv2.imwrite(ss, frame)
            print(f"  Screenshot saved: {ss}")
        elif key == ord('d'):
            SHOW_DEBUG = not SHOW_DEBUG
            print(f"  Debug overlay: {'ON' if SHOW_DEBUG else 'OFF'}")
        elif key == ord('+') or key == ord('='):
            CONFIG["downward_gaze_ratio_thresh"] = max(0.05, CONFIG["downward_gaze_ratio_thresh"] - 0.05)
            CONFIG["hand_below_desk_ratio_thresh"] = max(0.05, CONFIG["hand_below_desk_ratio_thresh"] - 0.05)
            CONFIG["head_turn_count_thresh"] = max(2, CONFIG["head_turn_count_thresh"] - 1)
            print(f"  MORE SENSITIVE: gaze>{CONFIG['downward_gaze_ratio_thresh']:.0%}, "
                  f"hand>{CONFIG['hand_below_desk_ratio_thresh']:.0%}, "
                  f"turns>{CONFIG['head_turn_count_thresh']}")
        elif key == ord('-'):
            CONFIG["downward_gaze_ratio_thresh"] = min(0.9, CONFIG["downward_gaze_ratio_thresh"] + 0.05)
            CONFIG["hand_below_desk_ratio_thresh"] = min(0.9, CONFIG["hand_below_desk_ratio_thresh"] + 0.05)
            CONFIG["head_turn_count_thresh"] += 1
            print(f"  LESS SENSITIVE: gaze>{CONFIG['downward_gaze_ratio_thresh']:.0%}, "
                  f"hand>{CONFIG['hand_below_desk_ratio_thresh']:.0%}, "
                  f"turns>{CONFIG['head_turn_count_thresh']}")

    # ── Cleanup ──
    cap.release()
    writer.release()
    pose_extractor.close()
    cv2.destroyAllWindows()

    # ── Report ──
    report = {
        "video": str(source),
        "total_frames_processed": frame_num,
        "fps": fps,
        "duration_seconds": round(frame_num / fps, 2),
        "students_tracked": len(student_states),
        "students_flagged": sum(1 for s in student_states.values() if len(s.alerts) > 0),
        "total_alerts": len(all_alerts),
        "alerts": all_alerts,
        "per_student_summary": {
            str(sid): {
                "total_frames": len(st.feature_buffer),
                "alerts": len(st.alerts),
                "details": st.alerts,
            } for sid, st in student_states.items()
        },
    }

    with open(CONFIG["output_report"], "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Output video  : {CONFIG['output_video']}")
    print(f"  Alert report  : {CONFIG['output_report']}")
    print(f"  Students found: {report['students_tracked']}")
    print(f"  Students flagged: {report['students_flagged']}")
    print(f"  Total alerts  : {report['total_alerts']}")
    print("=" * 60)
    return report


if __name__ == "__main__":
    if len(sys.argv) > 1:
        src = sys.argv[1]
        run_pipeline(int(src) if src.isdigit() else src)
    else:
        run_pipeline()
