"""
Stage 4: Feature Extraction for Golf Swing Analysis
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from .pose_estimator import (
    PoseResult, PoseLandmark, 
    get_landmark_position, calculate_angle_2d, calculate_line_angle
)
from .phase_detector import SwingSegmentation, SwingPhase, get_phase_at_frame


@dataclass
class SwingMetrics:
    """Extracted swing metrics."""
    # X-Factor metrics
    x_factor_at_address: Optional[float] = None
    x_factor_at_top: Optional[float] = None
    x_factor_stretch: Optional[float] = None  # Increase in X-factor during early downswing
    
    # Rotation metrics
    shoulder_rotation_at_top: Optional[float] = None
    hip_rotation_at_top: Optional[float] = None
    
    # Velocity metrics (degrees/second)
    peak_hip_velocity_pre_impact: Optional[float] = None
    hip_velocity_at_impact: Optional[float] = None
    peak_shoulder_velocity_post_impact: Optional[float] = None
    
    # Posture metrics
    spine_tilt_at_address: Optional[float] = None
    spine_tilt_at_impact: Optional[float] = None
    knee_flex_at_address: Optional[float] = None
    
    # Timing metrics
    downswing_duration: Optional[float] = None
    total_swing_duration: Optional[float] = None
    
    # Kinematic sequence
    kinematic_sequence_correct: Optional[bool] = None
    peak_velocity_order: List[str] = field(default_factory=list)
    
    # Raw data for debugging
    frame_metrics: Dict[int, dict] = field(default_factory=dict)


def calculate_shoulder_hip_angle(pose: PoseResult) -> Optional[Tuple[float, float]]:
    """
    Calculate shoulder and hip rotation angles from pose.
    
    Returns:
        (shoulder_angle, hip_angle) in degrees, or None if landmarks missing
    """
    # Get landmarks
    left_shoulder = get_landmark_position(pose, PoseLandmark.LEFT_SHOULDER)
    right_shoulder = get_landmark_position(pose, PoseLandmark.RIGHT_SHOULDER)
    left_hip = get_landmark_position(pose, PoseLandmark.LEFT_HIP)
    right_hip = get_landmark_position(pose, PoseLandmark.RIGHT_HIP)
    
    if any(p is None for p in [left_shoulder, right_shoulder, left_hip, right_hip]):
        return None
    
    # Calculate angles relative to horizontal
    shoulder_angle = calculate_line_angle(right_shoulder, left_shoulder)
    hip_angle = calculate_line_angle(right_hip, left_hip)
    
    return shoulder_angle, hip_angle


def calculate_x_factor(pose: PoseResult) -> Optional[float]:
    """
    Calculate X-factor (shoulder-hip separation angle).
    
    X-factor = |shoulder_rotation - hip_rotation|
    """
    angles = calculate_shoulder_hip_angle(pose)
    if angles is None:
        return None
    
    shoulder_angle, hip_angle = angles
    return abs(shoulder_angle - hip_angle)


def calculate_spine_tilt(pose: PoseResult) -> Optional[float]:
    """
    Calculate spine tilt (forward lean angle).
    
    Measured as angle between shoulder midpoint - hip midpoint line and vertical.
    """
    left_shoulder = get_landmark_position(pose, PoseLandmark.LEFT_SHOULDER)
    right_shoulder = get_landmark_position(pose, PoseLandmark.RIGHT_SHOULDER)
    left_hip = get_landmark_position(pose, PoseLandmark.LEFT_HIP)
    right_hip = get_landmark_position(pose, PoseLandmark.RIGHT_HIP)
    
    if any(p is None for p in [left_shoulder, right_shoulder, left_hip, right_hip]):
        return None
    
    # Calculate midpoints
    shoulder_mid = (
        (left_shoulder[0] + right_shoulder[0]) / 2,
        (left_shoulder[1] + right_shoulder[1]) / 2
    )
    hip_mid = (
        (left_hip[0] + right_hip[0]) / 2,
        (left_hip[1] + right_hip[1]) / 2
    )
    
    # Angle from vertical (90 degrees = vertical)
    spine_angle = calculate_line_angle(hip_mid, shoulder_mid)
    
    # Convert to tilt from vertical
    tilt = 90 - spine_angle
    return tilt


def calculate_knee_flex(pose: PoseResult, side: str = "left") -> Optional[float]:
    """
    Calculate knee flexion angle.
    
    Args:
        pose: Pose result
        side: "left" or "right"
        
    Returns:
        Knee angle in degrees (180 = straight leg)
    """
    if side == "left":
        hip = get_landmark_position(pose, PoseLandmark.LEFT_HIP)
        knee = get_landmark_position(pose, PoseLandmark.LEFT_KNEE)
        ankle = get_landmark_position(pose, PoseLandmark.LEFT_ANKLE)
    else:
        hip = get_landmark_position(pose, PoseLandmark.RIGHT_HIP)
        knee = get_landmark_position(pose, PoseLandmark.RIGHT_KNEE)
        ankle = get_landmark_position(pose, PoseLandmark.RIGHT_ANKLE)
    
    if any(p is None for p in [hip, knee, ankle]):
        return None
    
    return calculate_angle_2d(hip, knee, ankle)


def calculate_rotation_velocity(
    angles: List[Optional[float]],
    timestamps: List[float]
) -> np.ndarray:
    """
    Calculate rotational velocity from angle time series.
    
    Returns velocity in degrees/second.
    """
    angles_array = np.array([a if a is not None else np.nan for a in angles])
    
    # Interpolate NaN values
    mask = ~np.isnan(angles_array)
    if not np.any(mask):
        return np.zeros(len(angles))
    
    angles_array = np.interp(
        np.arange(len(angles_array)),
        np.where(mask)[0],
        angles_array[mask]
    )
    
    # Calculate velocity
    dt = np.diff(timestamps)
    dt = np.append(dt, dt[-1] if len(dt) > 0 else 1.0)
    
    velocity = np.gradient(angles_array) / (dt + 1e-6)
    return velocity


def extract_swing_metrics(
    poses: List[Optional[PoseResult]],
    timestamps: List[float],
    segmentation: SwingSegmentation
) -> SwingMetrics:
    """
    Extract all swing metrics from pose sequence.
    
    Args:
        poses: List of pose results
        timestamps: Frame timestamps
        segmentation: Swing phase segmentation
        
    Returns:
        SwingMetrics with all extracted features
    """
    metrics = SwingMetrics()
    
    if not segmentation.swing_detected:
        return metrics
    
    # Calculate per-frame metrics
    x_factors = []
    shoulder_angles = []
    hip_angles = []
    spine_tilts = []
    
    for i, pose in enumerate(poses):
        frame_data = {}
        
        if pose is not None:
            # X-factor
            xf = calculate_x_factor(pose)
            x_factors.append(xf)
            frame_data["x_factor"] = xf
            
            # Shoulder and hip angles
            angles = calculate_shoulder_hip_angle(pose)
            if angles:
                shoulder_angles.append(angles[0])
                hip_angles.append(angles[1])
                frame_data["shoulder_angle"] = angles[0]
                frame_data["hip_angle"] = angles[1]
            else:
                shoulder_angles.append(None)
                hip_angles.append(None)
            
            # Spine tilt
            tilt = calculate_spine_tilt(pose)
            spine_tilts.append(tilt)
            frame_data["spine_tilt"] = tilt
            
            # Knee flex (at address)
            if get_phase_at_frame(segmentation, i) == SwingPhase.ADDRESS:
                knee_flex = calculate_knee_flex(pose, "left")
                if knee_flex is not None and metrics.knee_flex_at_address is None:
                    metrics.knee_flex_at_address = knee_flex
        else:
            x_factors.append(None)
            shoulder_angles.append(None)
            hip_angles.append(None)
            spine_tilts.append(None)
        
        metrics.frame_metrics[i] = frame_data
    
    # Extract phase-specific metrics
    for phase_segment in segmentation.phases:
        phase = phase_segment.phase
        start = phase_segment.start_frame
        end = phase_segment.end_frame
        
        if phase == SwingPhase.ADDRESS and start < len(x_factors):
            metrics.x_factor_at_address = x_factors[start]
            metrics.spine_tilt_at_address = spine_tilts[start] if start < len(spine_tilts) else None
        
        elif phase == SwingPhase.TOP:
            if start < len(x_factors):
                metrics.x_factor_at_top = x_factors[start]
            if start < len(shoulder_angles):
                metrics.shoulder_rotation_at_top = shoulder_angles[start]
            if start < len(hip_angles):
                metrics.hip_rotation_at_top = hip_angles[start]
        
        elif phase == SwingPhase.DOWNSWING:
            metrics.downswing_duration = phase_segment.end_time - phase_segment.start_time
            
            # X-factor stretch (increase during early downswing)
            if metrics.x_factor_at_top is not None:
                mid_downswing = start + (end - start) // 3
                if mid_downswing < len(x_factors) and x_factors[mid_downswing] is not None:
                    metrics.x_factor_stretch = x_factors[mid_downswing] - metrics.x_factor_at_top
        
        elif phase == SwingPhase.IMPACT:
            if start < len(spine_tilts):
                metrics.spine_tilt_at_impact = spine_tilts[start]
    
    # Calculate velocities
    hip_velocity = calculate_rotation_velocity(hip_angles, timestamps)
    shoulder_velocity = calculate_rotation_velocity(shoulder_angles, timestamps)
    
    # Find peak velocities
    for phase_segment in segmentation.phases:
        phase = phase_segment.phase
        start = phase_segment.start_frame
        end = phase_segment.end_frame
        
        if phase == SwingPhase.DOWNSWING:
            if start < len(hip_velocity) and end <= len(hip_velocity):
                segment_vel = np.abs(hip_velocity[start:end])
                if len(segment_vel) > 0:
                    metrics.peak_hip_velocity_pre_impact = float(np.max(segment_vel))
        
        elif phase == SwingPhase.IMPACT:
            if start < len(hip_velocity):
                metrics.hip_velocity_at_impact = float(np.abs(hip_velocity[start]))
        
        elif phase == SwingPhase.FOLLOW_THROUGH:
            if start < len(shoulder_velocity) and end <= len(shoulder_velocity):
                segment_vel = np.abs(shoulder_velocity[start:end])
                if len(segment_vel) > 0:
                    metrics.peak_shoulder_velocity_post_impact = float(np.max(segment_vel))
    
    # Total swing duration
    if segmentation.swing_start_frame is not None and segmentation.swing_end_frame is not None:
        metrics.total_swing_duration = (
            timestamps[segmentation.swing_end_frame] - 
            timestamps[segmentation.swing_start_frame]
        )
    
    # Kinematic sequence analysis
    # Correct sequence: pelvis peaks before torso
    peak_hip_frame = np.argmax(np.abs(hip_velocity))
    peak_shoulder_frame = np.argmax(np.abs(shoulder_velocity))
    
    metrics.kinematic_sequence_correct = peak_hip_frame < peak_shoulder_frame
    
    if peak_hip_frame < peak_shoulder_frame:
        metrics.peak_velocity_order = ["pelvis", "shoulders"]
    else:
        metrics.peak_velocity_order = ["shoulders", "pelvis"]
    
    return metrics


def validate_metrics(metrics: SwingMetrics) -> dict:
    """
    Validate extracted metrics against expected ranges.
    
    Research benchmarks:
    - X-factor at top: 35-55 degrees (pros average ~45)
    - Downswing duration: 0.25-0.39s
    - Peak hip velocity: 300-400 deg/s (pros)
    """
    results = {
        "valid": True,
        "warnings": [],
        "in_range": {}
    }
    
    # X-factor validation
    if metrics.x_factor_at_top is not None:
        in_range = 35 <= metrics.x_factor_at_top <= 55
        results["in_range"]["x_factor_at_top"] = in_range
        if not in_range:
            results["warnings"].append(
                f"X-factor at top ({metrics.x_factor_at_top:.1f}°) outside expected range (35-55°)"
            )
    
    # Downswing duration validation
    if metrics.downswing_duration is not None:
        in_range = 0.2 <= metrics.downswing_duration <= 0.5
        results["in_range"]["downswing_duration"] = in_range
        if not in_range:
            results["warnings"].append(
                f"Downswing duration ({metrics.downswing_duration:.2f}s) outside expected range (0.2-0.5s)"
            )
    
    # Kinematic sequence validation
    if metrics.kinematic_sequence_correct is not None:
        results["in_range"]["kinematic_sequence"] = metrics.kinematic_sequence_correct
        if not metrics.kinematic_sequence_correct:
            results["warnings"].append(
                "Incorrect kinematic sequence: shoulders peaked before pelvis"
            )
    
    return results
