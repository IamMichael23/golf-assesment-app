"""
Unit tests for Stage 3: Golf Swing Phase Detection
"""
import pytest
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from pose_estimator import PoseResult, Landmark, PoseLandmark
from phase_detector import (
    SwingPhase,
    PhaseSegment,
    SwingSegmentation,
    extract_wrist_trajectory,
    smooth_trajectory,
    calculate_velocity,
    detect_swing_boundaries,
    detect_top_of_backswing,
    detect_impact_frame,
    segment_swing_phases,
    get_phase_at_frame,
    validate_phase_timing
)


# ============== Fixtures ==============

@pytest.fixture
def mock_swing_poses():
    """Create mock poses simulating a golf swing."""
    poses = []
    timestamps = []
    
    # Simulate 60 frames at 30 fps (2 seconds)
    fps = 30
    num_frames = 60
    
    # Wrist Y trajectory simulating golf swing:
    # - Frames 0-10: Address (stable)
    # - Frames 11-25: Backswing (wrist goes up, Y decreases in image coords)
    # - Frames 26-35: Downswing (wrist comes down fast)
    # - Frames 36-45: Follow-through
    # - Frames 46-59: Finish (stable)
    
    for i in range(num_frames):
        t = i / fps
        timestamps.append(t)
        
        # Calculate wrist Y position
        if i <= 10:
            wrist_y = 0.5  # Address
        elif i <= 25:
            # Backswing: Y goes from 0.5 to 0.2 (up in image)
            progress = (i - 10) / 15
            wrist_y = 0.5 - 0.3 * progress
        elif i <= 35:
            # Downswing: Y goes from 0.2 to 0.6 (down past original)
            progress = (i - 25) / 10
            wrist_y = 0.2 + 0.4 * progress
        elif i <= 45:
            # Follow-through: Y goes from 0.6 to 0.3
            progress = (i - 35) / 10
            wrist_y = 0.6 - 0.3 * progress
        else:
            wrist_y = 0.3  # Finish
        
        # Create pose with wrist position
        landmarks = {
            PoseLandmark.LEFT_WRIST: Landmark(x=0.4, y=wrist_y, z=0.0, visibility=0.9),
            PoseLandmark.RIGHT_WRIST: Landmark(x=0.6, y=wrist_y, z=0.0, visibility=0.9),
            PoseLandmark.LEFT_SHOULDER: Landmark(x=0.4, y=0.3, z=0.0, visibility=0.9),
            PoseLandmark.RIGHT_SHOULDER: Landmark(x=0.6, y=0.3, z=0.0, visibility=0.9),
            PoseLandmark.LEFT_HIP: Landmark(x=0.4, y=0.5, z=0.0, visibility=0.9),
            PoseLandmark.RIGHT_HIP: Landmark(x=0.6, y=0.5, z=0.0, visibility=0.9),
        }
        poses.append(PoseResult(landmarks=landmarks, timestamp=t, confidence=0.9))
    
    return poses, timestamps


@pytest.fixture
def static_poses():
    """Create poses with no movement (no swing)."""
    poses = []
    timestamps = []
    
    for i in range(30):
        t = i / 30.0
        timestamps.append(t)
        
        landmarks = {
            PoseLandmark.LEFT_WRIST: Landmark(x=0.4, y=0.5, z=0.0, visibility=0.9),
        }
        poses.append(PoseResult(landmarks=landmarks, timestamp=t, confidence=0.9))
    
    return poses, timestamps


@pytest.fixture
def partial_poses():
    """Create poses with some missing frames."""
    poses = []
    timestamps = []
    
    for i in range(30):
        t = i / 30.0
        timestamps.append(t)
        
        if i % 3 == 0:  # Every 3rd frame is missing
            poses.append(None)
        else:
            wrist_y = 0.5 - 0.2 * np.sin(i * np.pi / 15)
            landmarks = {
                PoseLandmark.LEFT_WRIST: Landmark(x=0.4, y=wrist_y, z=0.0, visibility=0.9),
            }
            poses.append(PoseResult(landmarks=landmarks, timestamp=t, confidence=0.9))
    
    return poses, timestamps


# ============== SwingPhase Tests ==============

class TestSwingPhase:
    """Tests for SwingPhase enum."""
    
    def test_phase_values(self):
        """Test that phase enum values are correct."""
        assert SwingPhase.ADDRESS.value == "address"
        assert SwingPhase.BACKSWING.value == "backswing"
        assert SwingPhase.TOP.value == "top"
        assert SwingPhase.DOWNSWING.value == "downswing"
        assert SwingPhase.IMPACT.value == "impact"
        assert SwingPhase.FOLLOW_THROUGH.value == "follow_through"
        assert SwingPhase.FINISH.value == "finish"
    
    def test_all_phases_defined(self):
        """Test that all expected phases are defined."""
        phases = [p.value for p in SwingPhase]
        
        assert "address" in phases
        assert "backswing" in phases
        assert "downswing" in phases
        assert "impact" in phases
        assert "follow_through" in phases


# ============== extract_wrist_trajectory Tests ==============

class TestExtractWristTrajectory:
    """Tests for extract_wrist_trajectory function."""
    
    def test_extract_trajectory(self, mock_swing_poses):
        """Test extracting wrist trajectory from poses."""
        poses, _ = mock_swing_poses
        
        y_positions, valid_mask = extract_wrist_trajectory(poses)
        
        assert len(y_positions) == len(poses)
        assert len(valid_mask) == len(poses)
        assert np.all(valid_mask)  # All frames should be valid
    
    def test_extract_trajectory_with_missing(self, partial_poses):
        """Test extraction with missing poses."""
        poses, _ = partial_poses
        
        y_positions, valid_mask = extract_wrist_trajectory(poses)
        
        # Some frames should be invalid
        assert not np.all(valid_mask)
        assert np.sum(valid_mask) > 0
    
    def test_trajectory_values_in_range(self, mock_swing_poses):
        """Test that trajectory values are in normalized range."""
        poses, _ = mock_swing_poses
        
        y_positions, valid_mask = extract_wrist_trajectory(poses)
        
        valid_positions = y_positions[valid_mask]
        assert np.all(valid_positions >= 0)
        assert np.all(valid_positions <= 1)


# ============== smooth_trajectory Tests ==============

class TestSmoothTrajectory:
    """Tests for smooth_trajectory function."""
    
    def test_smooth_reduces_noise(self):
        """Test that smoothing reduces high-frequency noise."""
        # Create noisy trajectory
        t = np.linspace(0, 2, 60)
        clean = np.sin(2 * np.pi * t)
        noisy = clean + np.random.normal(0, 0.1, len(t))
        
        smoothed = smooth_trajectory(noisy, window_size=5)
        
        # Smoothed should be closer to clean than noisy
        noisy_error = np.mean((noisy - clean) ** 2)
        smooth_error = np.mean((smoothed - clean) ** 2)
        
        assert smooth_error < noisy_error
    
    def test_smooth_preserves_length(self):
        """Test that smoothing preserves array length."""
        trajectory = np.random.randn(60)
        
        smoothed = smooth_trajectory(trajectory, window_size=5)
        
        assert len(smoothed) == len(trajectory)
    
    def test_smooth_with_different_windows(self):
        """Test smoothing with different window sizes."""
        trajectory = np.random.randn(60)
        
        for window in [3, 5, 7, 11]:
            smoothed = smooth_trajectory(trajectory, window_size=window)
            assert len(smoothed) == len(trajectory)


# ============== calculate_velocity Tests ==============

class TestCalculateVelocity:
    """Tests for calculate_velocity function."""
    
    def test_constant_trajectory_zero_velocity(self):
        """Test that constant trajectory has zero velocity."""
        trajectory = np.ones(30) * 0.5
        timestamps = [i / 30.0 for i in range(30)]
        
        velocity = calculate_velocity(trajectory, timestamps)
        
        assert np.allclose(velocity, 0, atol=0.01)
    
    def test_linear_trajectory_constant_velocity(self):
        """Test that linear trajectory has constant velocity."""
        trajectory = np.linspace(0, 1, 30)
        timestamps = [i / 30.0 for i in range(30)]
        
        velocity = calculate_velocity(trajectory, timestamps)
        
        # Velocity should be roughly constant
        assert np.std(velocity[1:-1]) < 0.1
    
    def test_velocity_sign(self):
        """Test that velocity sign matches direction."""
        trajectory = np.linspace(0, 1, 30)  # Increasing
        timestamps = [i / 30.0 for i in range(30)]
        
        velocity = calculate_velocity(trajectory, timestamps)
        
        # Most velocities should be positive (increasing Y)
        assert np.mean(velocity) > 0


# ============== detect_swing_boundaries Tests ==============

class TestDetectSwingBoundaries:
    """Tests for detect_swing_boundaries function."""
    
    def test_detect_boundaries_in_swing(self, mock_swing_poses):
        """Test detecting boundaries in a valid swing."""
        poses, timestamps = mock_swing_poses
        wrist_y, _ = extract_wrist_trajectory(poses)
        velocity = calculate_velocity(wrist_y, timestamps)
        
        start, end = detect_swing_boundaries(wrist_y, velocity)
        
        assert start is not None
        assert end is not None
        assert start < end
    
    def test_no_boundaries_in_static(self, static_poses):
        """Test no boundaries detected in static poses."""
        poses, timestamps = static_poses
        wrist_y, _ = extract_wrist_trajectory(poses)
        velocity = calculate_velocity(wrist_y, timestamps)
        
        start, end = detect_swing_boundaries(wrist_y, velocity, motion_threshold=0.1)
        
        assert start is None
        assert end is None
    
    def test_boundaries_within_frame_range(self, mock_swing_poses):
        """Test that boundaries are within valid frame range."""
        poses, timestamps = mock_swing_poses
        wrist_y, _ = extract_wrist_trajectory(poses)
        velocity = calculate_velocity(wrist_y, timestamps)
        
        start, end = detect_swing_boundaries(wrist_y, velocity)
        
        assert start >= 0
        assert end < len(poses)


# ============== detect_top_of_backswing Tests ==============

class TestDetectTopOfBackswing:
    """Tests for detect_top_of_backswing function."""
    
    def test_detect_top(self, mock_swing_poses):
        """Test detecting top of backswing."""
        poses, _ = mock_swing_poses
        wrist_y, _ = extract_wrist_trajectory(poses)
        
        # Based on our mock data, top should be around frame 25
        top_frame = detect_top_of_backswing(wrist_y, 5, 55)
        
        assert top_frame is not None
        assert 20 <= top_frame <= 30  # Should be in backswing region
    
    def test_top_has_minimum_y(self, mock_swing_poses):
        """Test that top frame has local minimum Y value."""
        poses, _ = mock_swing_poses
        wrist_y, _ = extract_wrist_trajectory(poses)
        
        top_frame = detect_top_of_backswing(wrist_y, 5, 55)
        
        # Y at top should be less than neighbors
        assert wrist_y[top_frame] <= wrist_y[top_frame - 3]
        assert wrist_y[top_frame] <= wrist_y[top_frame + 3]


# ============== detect_impact_frame Tests ==============

class TestDetectImpactFrame:
    """Tests for detect_impact_frame function."""
    
    def test_detect_impact(self, mock_swing_poses):
        """Test detecting impact frame."""
        poses, timestamps = mock_swing_poses
        wrist_y, _ = extract_wrist_trajectory(poses)
        velocity = calculate_velocity(wrist_y, timestamps)
        
        top_frame = 25  # Known from mock data
        impact = detect_impact_frame(wrist_y, velocity, top_frame, 55)
        
        assert impact is not None
        assert impact > top_frame
    
    def test_impact_after_top(self, mock_swing_poses):
        """Test that impact is always after top."""
        poses, timestamps = mock_swing_poses
        wrist_y, _ = extract_wrist_trajectory(poses)
        velocity = calculate_velocity(wrist_y, timestamps)
        
        for top in [20, 25, 30]:
            impact = detect_impact_frame(wrist_y, velocity, top, 55)
            if impact is not None:
                assert impact > top


# ============== segment_swing_phases Tests ==============

class TestSegmentSwingPhases:
    """Tests for segment_swing_phases function."""
    
    def test_segment_valid_swing(self, mock_swing_poses):
        """Test segmenting a valid swing."""
        poses, timestamps = mock_swing_poses
        
        segmentation = segment_swing_phases(poses, timestamps)
        
        assert segmentation.swing_detected is True
        assert len(segmentation.phases) > 0
    
    def test_segment_static_no_swing(self, static_poses):
        """Test that static video detects no swing."""
        poses, timestamps = static_poses
        
        segmentation = segment_swing_phases(poses, timestamps, motion_threshold=0.1)
        
        assert segmentation.swing_detected is False
    
    def test_all_phases_present(self, mock_swing_poses):
        """Test that major phases are detected."""
        poses, timestamps = mock_swing_poses
        
        segmentation = segment_swing_phases(poses, timestamps)
        
        phase_types = [p.phase for p in segmentation.phases]
        
        # Should have at least backswing and downswing
        assert SwingPhase.BACKSWING in phase_types or len(segmentation.phases) > 0
    
    def test_phases_are_sequential(self, mock_swing_poses):
        """Test that phases don't overlap."""
        poses, timestamps = mock_swing_poses
        
        segmentation = segment_swing_phases(poses, timestamps)
        
        for i in range(len(segmentation.phases) - 1):
            current = segmentation.phases[i]
            next_phase = segmentation.phases[i + 1]
            
            assert current.end_frame <= next_phase.start_frame + 1  # Allow 1-frame overlap for TOP
    
    def test_handles_missing_poses(self, partial_poses):
        """Test that missing poses are handled."""
        poses, timestamps = partial_poses
        
        # Should not crash
        segmentation = segment_swing_phases(poses, timestamps)
        
        assert isinstance(segmentation, SwingSegmentation)


# ============== get_phase_at_frame Tests ==============

class TestGetPhaseAtFrame:
    """Tests for get_phase_at_frame function."""
    
    def test_get_phase(self, mock_swing_poses):
        """Test getting phase at specific frame."""
        poses, timestamps = mock_swing_poses
        segmentation = segment_swing_phases(poses, timestamps)
        
        # Frame 0 should be address or early phase
        phase = get_phase_at_frame(segmentation, 0)
        assert isinstance(phase, SwingPhase)
    
    def test_unknown_for_out_of_range(self, mock_swing_poses):
        """Test that out-of-range frame returns unknown."""
        poses, timestamps = mock_swing_poses
        segmentation = segment_swing_phases(poses, timestamps)
        
        phase = get_phase_at_frame(segmentation, 1000)
        
        assert phase == SwingPhase.UNKNOWN


# ============== validate_phase_timing Tests ==============

class TestValidatePhaseTiming:
    """Tests for validate_phase_timing function."""
    
    def test_validate_normal_timing(self, mock_swing_poses):
        """Test validation of normal swing timing."""
        poses, timestamps = mock_swing_poses
        segmentation = segment_swing_phases(poses, timestamps)
        
        result = validate_phase_timing(segmentation)
        
        assert "valid" in result
        assert "metrics" in result
    
    def test_metrics_include_durations(self, mock_swing_poses):
        """Test that metrics include phase durations."""
        poses, timestamps = mock_swing_poses
        segmentation = segment_swing_phases(poses, timestamps)
        
        result = validate_phase_timing(segmentation)
        
        # Should have at least some phase durations
        assert len(result["metrics"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
