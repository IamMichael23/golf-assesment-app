"""
Stage 2: Pose Estimation using MediaPipe
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import IntEnum


class PoseLandmark(IntEnum):
    """MediaPipe pose landmark indices."""
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


@dataclass
class Landmark:
    x: float  # Normalized [0, 1]
    y: float  # Normalized [0, 1]
    z: float  # Depth (relative)
    visibility: float  # Confidence [0, 1]


@dataclass
class PoseResult:
    landmarks: Dict[int, Landmark]
    timestamp: float
    confidence: float


class PoseEstimator:
    """Wrapper for MediaPipe Pose estimation."""
    
    # Key landmarks for golf analysis
    GOLF_LANDMARKS = [
        PoseLandmark.LEFT_SHOULDER,
        PoseLandmark.RIGHT_SHOULDER,
        PoseLandmark.LEFT_HIP,
        PoseLandmark.RIGHT_HIP,
        PoseLandmark.LEFT_WRIST,
        PoseLandmark.RIGHT_WRIST,
        PoseLandmark.LEFT_ELBOW,
        PoseLandmark.RIGHT_ELBOW,
        PoseLandmark.LEFT_KNEE,
        PoseLandmark.RIGHT_KNEE,
        PoseLandmark.LEFT_ANKLE,
        PoseLandmark.RIGHT_ANKLE,
    ]
    
    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._pose = None
    
    def _init_mediapipe(self):
        """Lazy initialization of MediaPipe."""
        if self._pose is None:
            try:
                import mediapipe as mp
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=2,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence
                )
            except ImportError:
                raise ImportError("MediaPipe not installed. Run: pip install mediapipe")
    
    def estimate_pose(self, frame: np.ndarray, timestamp: float = 0.0) -> Optional[PoseResult]:
        """
        Estimate pose from a single frame.
        
        Args:
            frame: RGB image as numpy array
            timestamp: Frame timestamp in seconds
            
        Returns:
            PoseResult or None if no pose detected
        """
        self._init_mediapipe()
        
        results = self._pose.process(frame)
        
        if not results.pose_landmarks:
            return None
        
        landmarks = {}
        total_visibility = 0.0
        
        for idx, lm in enumerate(results.pose_landmarks.landmark):
            landmarks[idx] = Landmark(
                x=lm.x,
                y=lm.y,
                z=lm.z,
                visibility=lm.visibility
            )
            total_visibility += lm.visibility
        
        avg_confidence = total_visibility / len(landmarks)
        
        return PoseResult(
            landmarks=landmarks,
            timestamp=timestamp,
            confidence=avg_confidence
        )
    
    def estimate_poses_batch(
        self,
        frames: List[np.ndarray],
        timestamps: List[float]
    ) -> List[Optional[PoseResult]]:
        """Estimate poses for a batch of frames."""
        return [
            self.estimate_pose(frame, ts)
            for frame, ts in zip(frames, timestamps)
        ]
    
    def close(self):
        """Release resources."""
        if self._pose:
            self._pose.close()
            self._pose = None


def calculate_angle_2d(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float]
) -> float:
    """
    Calculate angle at p2 formed by p1-p2-p3 in 2D.
    
    Returns angle in degrees [0, 180].
    """
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
    
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    
    return np.degrees(np.arccos(cos_angle))


def calculate_line_angle(
    p1: Tuple[float, float],
    p2: Tuple[float, float]
) -> float:
    """
    Calculate angle of line p1-p2 relative to horizontal.
    
    Returns angle in degrees [-180, 180].
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    
    return np.degrees(np.arctan2(dy, dx))


def get_landmark_position(pose: PoseResult, landmark_id: int) -> Optional[Tuple[float, float]]:
    """Extract (x, y) position from pose result."""
    if landmark_id not in pose.landmarks:
        return None
    lm = pose.landmarks[landmark_id]
    return (lm.x, lm.y)


def validate_pose_quality(pose: PoseResult, min_visibility: float = 0.5) -> dict:
    """
    Validate pose detection quality for golf analysis.
    """
    results = {
        "valid": True,
        "warnings": [],
        "missing_landmarks": []
    }
    
    for lm_id in PoseEstimator.GOLF_LANDMARKS:
        if lm_id not in pose.landmarks:
            results["missing_landmarks"].append(PoseLandmark(lm_id).name)
            results["valid"] = False
        elif pose.landmarks[lm_id].visibility < min_visibility:
            results["warnings"].append(
                f"{PoseLandmark(lm_id).name} has low visibility ({pose.landmarks[lm_id].visibility:.2f})"
            )
    
    if results["missing_landmarks"]:
        results["errors"] = [f"Missing landmarks: {', '.join(results['missing_landmarks'])}"]
    
    return results
