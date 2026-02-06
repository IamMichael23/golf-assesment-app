"""
Stage 1: Video Ingestion & Frame Extraction
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class VideoMetadata:
    fps: float
    frame_count: int
    width: int
    height: int
    duration_seconds: float


@dataclass
class ExtractedFrames:
    frames: List[np.ndarray]
    timestamps: List[float]
    metadata: VideoMetadata


def get_video_metadata(video_path: str) -> VideoMetadata:
    """Extract metadata from video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    cap.release()
    
    return VideoMetadata(
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        duration_seconds=duration
    )


def extract_frames(
    video_path: str,
    target_fps: Optional[float] = None,
    max_frames: Optional[int] = None
) -> ExtractedFrames:
    """
    Extract frames from video file.
    
    Args:
        video_path: Path to video file
        target_fps: Target FPS for extraction (None = use original)
        max_frames: Maximum number of frames to extract
    
    Returns:
        ExtractedFrames with frames, timestamps, and metadata
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    metadata = get_video_metadata(video_path)
    
    # Calculate frame skip for target FPS
    frame_skip = 1
    if target_fps and target_fps < metadata.fps:
        frame_skip = int(metadata.fps / target_fps)
    
    frames = []
    timestamps = []
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % frame_skip == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamps.append(frame_idx / metadata.fps)
            
            if max_frames and len(frames) >= max_frames:
                break
        
        frame_idx += 1
    
    cap.release()
    
    return ExtractedFrames(
        frames=frames,
        timestamps=timestamps,
        metadata=metadata
    )


def validate_video_quality(metadata: VideoMetadata) -> dict:
    """
    Validate video quality for golf swing analysis.
    
    Returns dict with validation results and warnings.
    """
    results = {
        "valid": True,
        "warnings": [],
        "errors": []
    }
    
    # FPS check
    if metadata.fps < 30:
        results["errors"].append(f"FPS too low ({metadata.fps}). Minimum 30 FPS required.")
        results["valid"] = False
    elif metadata.fps < 60:
        results["warnings"].append(f"FPS is {metadata.fps}. 60+ FPS recommended for better accuracy.")
    
    # Duration check (golf swing ~1-2 seconds)
    if metadata.duration_seconds > 120:
        results["warnings"].append("Video longer than 2 minutes. Consider trimming to swing segment.")
    
    if metadata.duration_seconds < 0.5:
        results["errors"].append("Video too short. Minimum 0.5 seconds required.")
        results["valid"] = False
    
    # Resolution check
    min_dimension = min(metadata.width, metadata.height)
    if min_dimension < 480:
        results["warnings"].append(f"Low resolution ({metadata.width}x{metadata.height}). 720p+ recommended.")
    
    return results


def interpolate_frames(
    frames: List[np.ndarray],
    timestamps: List[float],
    target_fps: float
) -> Tuple[List[np.ndarray], List[float]]:
    """
    Interpolate frames to achieve target FPS.
    Uses simple linear interpolation between frames.
    """
    if len(frames) < 2:
        return frames, timestamps
    
    current_fps = len(frames) / (timestamps[-1] - timestamps[0])
    if current_fps >= target_fps:
        return frames, timestamps
    
    new_frames = []
    new_timestamps = []
    
    target_interval = 1.0 / target_fps
    current_time = timestamps[0]
    
    while current_time <= timestamps[-1]:
        # Find surrounding frames
        idx = 0
        for i, t in enumerate(timestamps):
            if t > current_time:
                break
            idx = i
        
        if idx >= len(frames) - 1:
            new_frames.append(frames[-1])
        else:
            # Linear interpolation
            t1, t2 = timestamps[idx], timestamps[idx + 1]
            alpha = (current_time - t1) / (t2 - t1) if t2 != t1 else 0
            interpolated = cv2.addWeighted(
                frames[idx], 1 - alpha,
                frames[idx + 1], alpha,
                0
            )
            new_frames.append(interpolated)
        
        new_timestamps.append(current_time)
        current_time += target_interval
    
    return new_frames, new_timestamps
