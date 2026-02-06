"""
Stage 3: Golf Swing Phase Detection
"""
import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .pose_estimator import PoseResult, PoseLandmark, get_landmark_position


class SwingPhase(Enum):
    """Golf swing phases."""
    UNKNOWN = "unknown"
    ADDRESS = "address"
    BACKSWING = "backswing"
    TOP = "top"
    DOWNSWING = "downswing"
    IMPACT = "impact"
    FOLLOW_THROUGH = "follow_through"
    FINISH = "finish"


@dataclass
class PhaseSegment:
    phase: SwingPhase
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    confidence: float


@dataclass
class SwingSegmentation:
    phases: List[PhaseSegment]
    total_frames: int
    swing_detected: bool
    swing_start_frame: Optional[int]
    swing_end_frame: Optional[int]


def extract_wrist_trajectory(
    poses: List[Optional[PoseResult]],
    use_lead_wrist: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract wrist Y-position trajectory from pose sequence.
    
    Args:
        poses: List of pose results
        use_lead_wrist: Use lead (left for right-handed) wrist
        
    Returns:
        (y_positions, valid_mask) arrays
    """
    wrist_id = PoseLandmark.LEFT_WRIST if use_lead_wrist else PoseLandmark.RIGHT_WRIST
    
    y_positions = np.zeros(len(poses))
    valid_mask = np.zeros(len(poses), dtype=bool)
    
    for i, pose in enumerate(poses):
        if pose is None:
            continue
        pos = get_landmark_position(pose, wrist_id)
        if pos is not None:
            y_positions[i] = pos[1]  # Y coordinate (normalized)
            valid_mask[i] = True
    
    return y_positions, valid_mask


def smooth_trajectory(
    trajectory: np.ndarray,
    window_size: int = 5
) -> np.ndarray:
    """Apply moving average smoothing to trajectory."""
    return uniform_filter1d(trajectory, size=window_size, mode='nearest')


def calculate_velocity(
    trajectory: np.ndarray,
    timestamps: List[float]
) -> np.ndarray:
    """Calculate velocity from position trajectory."""
    if len(trajectory) < 2:
        return np.zeros_like(trajectory)
    
    dt = np.diff(timestamps)
    dt = np.append(dt, dt[-1])  # Pad to match length
    
    velocity = np.gradient(trajectory) / (dt + 1e-6)
    return velocity


def detect_swing_boundaries(
    wrist_y: np.ndarray,
    velocity: np.ndarray,
    motion_threshold: float = 0.01
) -> Tuple[Optional[int], Optional[int]]:
    """
    Detect swing start and end frames based on wrist motion.
    
    Returns:
        (start_frame, end_frame) or (None, None) if no swing detected
    """
    # Find frames with significant motion
    motion_mask = np.abs(velocity) > motion_threshold
    
    if not np.any(motion_mask):
        return None, None
    
    motion_indices = np.where(motion_mask)[0]
    start_frame = motion_indices[0]
    end_frame = motion_indices[-1]
    
    # Extend slightly to include address and finish
    start_frame = max(0, start_frame - 5)
    end_frame = min(len(wrist_y) - 1, end_frame + 5)
    
    return start_frame, end_frame


def detect_top_of_backswing(
    wrist_y: np.ndarray,
    start_frame: int,
    end_frame: int
) -> Optional[int]:
    """
    Detect the top of backswing (highest wrist position).
    
    Note: In image coordinates, Y increases downward, so we look for minimum.
    But wrist goes UP during backswing, so we look for the local minimum
    in the first half of the swing (backswing).
    """
    swing_length = end_frame - start_frame
    search_end = start_frame + swing_length // 2
    
    if search_end <= start_frame:
        return None
    
    segment = wrist_y[start_frame:search_end]
    
    # Find minimum Y (highest position in image coords)
    min_idx = np.argmin(segment)
    
    return start_frame + min_idx


def detect_impact_frame(
    wrist_y: np.ndarray,
    velocity: np.ndarray,
    top_frame: int,
    end_frame: int
) -> Optional[int]:
    """
    Detect impact frame based on velocity characteristics.
    
    Impact typically occurs when:
    - Wrist is near lowest point after downswing
    - Velocity changes sign (decelerating)
    """
    if top_frame >= end_frame:
        return None
    
    segment_velocity = velocity[top_frame:end_frame]
    
    # Find where velocity changes from negative to positive (decelerating down, then up)
    sign_changes = np.where(np.diff(np.sign(segment_velocity)))[0]
    
    if len(sign_changes) > 0:
        # First sign change after top is likely impact
        return top_frame + sign_changes[0]
    
    # Fallback: find maximum downward velocity and offset
    max_vel_idx = np.argmin(segment_velocity)
    return top_frame + max_vel_idx


def segment_swing_phases(
    poses: List[Optional[PoseResult]],
    timestamps: List[float],
    smoothing_window: int = 5,
    motion_threshold: float = 0.01
) -> SwingSegmentation:
    """
    Segment golf swing into phases.
    
    Args:
        poses: List of pose results per frame
        timestamps: Frame timestamps
        smoothing_window: Window size for trajectory smoothing
        motion_threshold: Minimum velocity to consider as motion
        
    Returns:
        SwingSegmentation with detected phases
    """
    # Extract and smooth wrist trajectory
    wrist_y, valid_mask = extract_wrist_trajectory(poses)
    
    if not np.any(valid_mask):
        return SwingSegmentation(
            phases=[],
            total_frames=len(poses),
            swing_detected=False,
            swing_start_frame=None,
            swing_end_frame=None
        )
    
    # Interpolate missing values
    valid_indices = np.where(valid_mask)[0]
    all_indices = np.arange(len(wrist_y))
    wrist_y = np.interp(all_indices, valid_indices, wrist_y[valid_mask])
    
    # Smooth trajectory
    wrist_y_smooth = smooth_trajectory(wrist_y, smoothing_window)
    
    # Calculate velocity
    velocity = calculate_velocity(wrist_y_smooth, timestamps)
    
    # Detect swing boundaries
    start_frame, end_frame = detect_swing_boundaries(wrist_y_smooth, velocity, motion_threshold)
    
    if start_frame is None:
        return SwingSegmentation(
            phases=[],
            total_frames=len(poses),
            swing_detected=False,
            swing_start_frame=None,
            swing_end_frame=None
        )
    
    # Detect key frames
    top_frame = detect_top_of_backswing(wrist_y_smooth, start_frame, end_frame)
    impact_frame = None
    
    if top_frame is not None:
        impact_frame = detect_impact_frame(wrist_y_smooth, velocity, top_frame, end_frame)
    
    # Build phase segments
    phases = []
    
    # Address
    if start_frame > 0:
        phases.append(PhaseSegment(
            phase=SwingPhase.ADDRESS,
            start_frame=0,
            end_frame=start_frame,
            start_time=timestamps[0],
            end_time=timestamps[start_frame],
            confidence=0.8
        ))
    
    # Backswing
    if top_frame is not None and top_frame > start_frame:
        phases.append(PhaseSegment(
            phase=SwingPhase.BACKSWING,
            start_frame=start_frame,
            end_frame=top_frame,
            start_time=timestamps[start_frame],
            end_time=timestamps[top_frame],
            confidence=0.8
        ))
        
        # Top
        phases.append(PhaseSegment(
            phase=SwingPhase.TOP,
            start_frame=top_frame,
            end_frame=top_frame + 1,
            start_time=timestamps[top_frame],
            end_time=timestamps[min(top_frame + 1, len(timestamps) - 1)],
            confidence=0.7
        ))
    
    # Downswing
    if top_frame is not None and impact_frame is not None and impact_frame > top_frame:
        phases.append(PhaseSegment(
            phase=SwingPhase.DOWNSWING,
            start_frame=top_frame,
            end_frame=impact_frame,
            start_time=timestamps[top_frame],
            end_time=timestamps[impact_frame],
            confidence=0.8
        ))
        
        # Impact
        phases.append(PhaseSegment(
            phase=SwingPhase.IMPACT,
            start_frame=impact_frame,
            end_frame=impact_frame + 1,
            start_time=timestamps[impact_frame],
            end_time=timestamps[min(impact_frame + 1, len(timestamps) - 1)],
            confidence=0.7
        ))
    
    # Follow-through
    if impact_frame is not None and end_frame > impact_frame:
        phases.append(PhaseSegment(
            phase=SwingPhase.FOLLOW_THROUGH,
            start_frame=impact_frame,
            end_frame=end_frame,
            start_time=timestamps[impact_frame],
            end_time=timestamps[end_frame],
            confidence=0.8
        ))
    
    # Finish
    if end_frame < len(poses) - 1:
        phases.append(PhaseSegment(
            phase=SwingPhase.FINISH,
            start_frame=end_frame,
            end_frame=len(poses) - 1,
            start_time=timestamps[end_frame],
            end_time=timestamps[-1],
            confidence=0.8
        ))
    
    return SwingSegmentation(
        phases=phases,
        total_frames=len(poses),
        swing_detected=True,
        swing_start_frame=start_frame,
        swing_end_frame=end_frame
    )


def get_phase_at_frame(segmentation: SwingSegmentation, frame_idx: int) -> SwingPhase:
    """Get the swing phase at a specific frame."""
    for segment in segmentation.phases:
        if segment.start_frame <= frame_idx < segment.end_frame:
            return segment.phase
    return SwingPhase.UNKNOWN


def validate_phase_timing(segmentation: SwingSegmentation) -> dict:
    """
    Validate swing phase timing against expected ranges.
    
    Research benchmarks:
    - Downswing duration: 0.25-0.39s
    - Total swing: ~1.0s
    """
    results = {
        "valid": True,
        "warnings": [],
        "metrics": {}
    }
    
    for phase in segmentation.phases:
        duration = phase.end_time - phase.start_time
        results["metrics"][phase.phase.value] = duration
        
        if phase.phase == SwingPhase.DOWNSWING:
            if duration < 0.15:
                results["warnings"].append(f"Downswing too fast ({duration:.2f}s). May indicate tracking issues.")
            elif duration > 0.5:
                results["warnings"].append(f"Downswing too slow ({duration:.2f}s). Expected 0.25-0.39s.")
    
    return results
