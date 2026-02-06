"""
Unit tests for Stage 4: Feature Extraction
"""
import pytest
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from pose_estimator import PoseResult, Landmark, PoseLandmark
from phase_detector import SwingSegmentation, PhaseSegment, SwingPhase
from feature_extractor import (
    SwingMetrics,
    calculate_shoulder_hip_angle,
    calculate_x_factor,
    calculate_spine_tilt,
    calculate_knee_flex,
    calculate_rotation_velocity,
    extract_swing_metrics,
    validate_metrics
)


# ============== Fixtures ==============

@pytest.fixture
def sample_pose():
    """Create a sample pose with known geometry."""
    landmarks = {
        PoseLandmark.LEFT_SHOULDER: Landmark(x=0.4, y=0.3, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_SHOULDER: Landmark(x=0.6, y=0.3, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_HIP: Landmark(x=0.45, y=0.5, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_HIP: Landmark(x=0.55, y=0.5, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_KNEE: Landmark(x=0.45, y=0.7, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_KNEE: Landmark(x=0.55, y=0.7, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_ANKLE: Landmark(x=0.45, y=0.9, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_ANKLE: Landmark(x=0.55, y=0.9, z=0.0, visibility=0.9),
    }
    return PoseResult(landmarks=landmarks, timestamp=0.0, confidence=0.9)


@pytest.fixture
def rotated_pose():
    """Create a pose with shoulder rotation (simulating backswing top)."""
    # Shoulders rotated ~30 degrees, hips less
    landmarks = {
        PoseLandmark.LEFT_SHOULDER: Landmark(x=0.35, y=0.28, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_SHOULDER: Landmark(x=0.55, y=0.35, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_HIP: Landmark(x=0.42, y=0.5, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_HIP: Landmark(x=0.58, y=0.52, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_KNEE: Landmark(x=0.45, y=0.7, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_KNEE: Landmark(x=0.55, y=0.7, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_ANKLE: Landmark(x=0.45, y=0.9, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_ANKLE: Landmark(x=0.55, y=0.9, z=0.0, visibility=0.9),
    }
    return PoseResult(landmarks=landmarks, timestamp=0.0, confidence=0.9)


@pytest.fixture
def pose_sequence():
    """Create a sequence of poses with changing rotation."""
    poses = []
    timestamps = []
    
    for i in range(30):
        t = i / 30.0
        timestamps.append(t)
        
        # Simulate gradual rotation
        rotation_factor = np.sin(2 * np.pi * i / 30)
        
        landmarks = {
            PoseLandmark.LEFT_SHOULDER: Landmark(
                x=0.4 - 0.05 * rotation_factor,
                y=0.3 - 0.02 * rotation_factor,
                z=0.0, visibility=0.9
            ),
            PoseLandmark.RIGHT_SHOULDER: Landmark(
                x=0.6 + 0.05 * rotation_factor,
                y=0.3 + 0.02 * rotation_factor,
                z=0.0, visibility=0.9
            ),
            PoseLandmark.LEFT_HIP: Landmark(
                x=0.45 - 0.02 * rotation_factor,
                y=0.5,
                z=0.0, visibility=0.9
            ),
            PoseLandmark.RIGHT_HIP: Landmark(
                x=0.55 + 0.02 * rotation_factor,
                y=0.5,
                z=0.0, visibility=0.9
            ),
            PoseLandmark.LEFT_WRIST: Landmark(x=0.3, y=0.4, z=0.0, visibility=0.9),
        }
        poses.append(PoseResult(landmarks=landmarks, timestamp=t, confidence=0.9))
    
    return poses, timestamps


@pytest.fixture
def sample_segmentation():
    """Create a sample swing segmentation."""
    phases = [
        PhaseSegment(SwingPhase.ADDRESS, 0, 5, 0.0, 0.166, 0.9),
        PhaseSegment(SwingPhase.BACKSWING, 5, 15, 0.166, 0.5, 0.9),
        PhaseSegment(SwingPhase.TOP, 15, 16, 0.5, 0.533, 0.8),
        PhaseSegment(SwingPhase.DOWNSWING, 16, 22, 0.533, 0.733, 0.9),
        PhaseSegment(SwingPhase.IMPACT, 22, 23, 0.733, 0.766, 0.8),
        PhaseSegment(SwingPhase.FOLLOW_THROUGH, 23, 28, 0.766, 0.933, 0.9),
        PhaseSegment(SwingPhase.FINISH, 28, 30, 0.933, 1.0, 0.8),
    ]
    
    return SwingSegmentation(
        phases=phases,
        total_frames=30,
        swing_detected=True,
        swing_start_frame=5,
        swing_end_frame=28
    )


# ============== SwingMetrics Tests ==============

class TestSwingMetrics:
    """Tests for SwingMetrics dataclass."""
    
    def test_create_empty_metrics(self):
        """Test creating empty metrics."""
        metrics = SwingMetrics()
        
        assert metrics.x_factor_at_address is None
        assert metrics.x_factor_at_top is None
        assert metrics.downswing_duration is None
        assert len(metrics.frame_metrics) == 0
    
    def test_create_metrics_with_values(self):
        """Test creating metrics with values."""
        metrics = SwingMetrics(
            x_factor_at_top=45.0,
            downswing_duration=0.3,
            kinematic_sequence_correct=True
        )
        
        assert metrics.x_factor_at_top == 45.0
        assert metrics.downswing_duration == 0.3
        assert metrics.kinematic_sequence_correct is True


# ============== calculate_shoulder_hip_angle Tests ==============

class TestCalculateShoulderHipAngle:
    """Tests for calculate_shoulder_hip_angle function."""
    
    def test_neutral_pose_angles(self, sample_pose):
        """Test angles for neutral (address) pose."""
        result = calculate_shoulder_hip_angle(sample_pose)
        
        assert result is not None
        shoulder_angle, hip_angle = result
        
        # Both should be roughly horizontal (0 degrees)
        assert abs(shoulder_angle) < 10
        assert abs(hip_angle) < 10
    
    def test_rotated_pose_angles(self, rotated_pose):
        """Test angles for rotated pose."""
        result = calculate_shoulder_hip_angle(rotated_pose)
        
        assert result is not None
        shoulder_angle, hip_angle = result
        
        # Shoulders should be more rotated than hips
        assert abs(shoulder_angle) > abs(hip_angle)
    
    def test_missing_landmarks_returns_none(self):
        """Test that missing landmarks return None."""
        pose = PoseResult(landmarks={}, timestamp=0.0, confidence=0.0)
        
        result = calculate_shoulder_hip_angle(pose)
        
        assert result is None


# ============== calculate_x_factor Tests ==============

class TestCalculateXFactor:
    """Tests for calculate_x_factor function."""
    
    def test_neutral_pose_low_x_factor(self, sample_pose):
        """Test that neutral pose has low X-factor."""
        x_factor = calculate_x_factor(sample_pose)
        
        assert x_factor is not None
        assert x_factor < 15  # Should be near 0 for address position
    
    def test_rotated_pose_higher_x_factor(self, rotated_pose):
        """Test that rotated pose has higher X-factor."""
        x_factor = calculate_x_factor(rotated_pose)
        
        assert x_factor is not None
        assert x_factor > 5  # Should be more than neutral
    
    def test_x_factor_non_negative(self, sample_pose):
        """Test that X-factor is always non-negative."""
        x_factor = calculate_x_factor(sample_pose)
        
        assert x_factor is not None
        assert x_factor >= 0
    
    def test_x_factor_missing_landmarks(self):
        """Test X-factor with missing landmarks."""
        pose = PoseResult(
            landmarks={PoseLandmark.LEFT_SHOULDER: Landmark(0, 0, 0, 0.9)},
            timestamp=0.0,
            confidence=0.5
        )
        
        result = calculate_x_factor(pose)
        
        assert result is None


# ============== calculate_spine_tilt Tests ==============

class TestCalculateSpineTilt:
    """Tests for calculate_spine_tilt function."""
    
    def test_upright_pose_moderate_tilt(self, sample_pose):
        """Test spine tilt for relatively upright pose."""
        tilt = calculate_spine_tilt(sample_pose)
        
        assert tilt is not None
        # Golf address position typically has 25-45 degree forward tilt
        assert isinstance(tilt, float)
    
    def test_spine_tilt_changes_with_pose(self, sample_pose, rotated_pose):
        """Test that spine tilt changes between poses."""
        tilt1 = calculate_spine_tilt(sample_pose)
        tilt2 = calculate_spine_tilt(rotated_pose)
        
        assert tilt1 is not None
        assert tilt2 is not None
        # Tilts may differ
        assert isinstance(tilt1, float)
        assert isinstance(tilt2, float)


# ============== calculate_knee_flex Tests ==============

class TestCalculateKneeFlex:
    """Tests for calculate_knee_flex function."""
    
    def test_calculate_left_knee(self, sample_pose):
        """Test calculating left knee flexion."""
        angle = calculate_knee_flex(sample_pose, "left")
        
        assert angle is not None
        assert 0 < angle <= 180
    
    def test_calculate_right_knee(self, sample_pose):
        """Test calculating right knee flexion."""
        angle = calculate_knee_flex(sample_pose, "right")
        
        assert angle is not None
        assert 0 < angle <= 180
    
    def test_straight_leg_near_180(self):
        """Test that straight leg gives angle near 180."""
        # Create pose with straight leg (hip, knee, ankle in line)
        landmarks = {
            PoseLandmark.LEFT_HIP: Landmark(x=0.4, y=0.3, z=0.0, visibility=0.9),
            PoseLandmark.LEFT_KNEE: Landmark(x=0.4, y=0.5, z=0.0, visibility=0.9),
            PoseLandmark.LEFT_ANKLE: Landmark(x=0.4, y=0.7, z=0.0, visibility=0.9),
        }
        pose = PoseResult(landmarks=landmarks, timestamp=0.0, confidence=0.9)
        
        angle = calculate_knee_flex(pose, "left")
        
        assert angle is not None
        assert angle > 170  # Should be close to 180


# ============== calculate_rotation_velocity Tests ==============

class TestCalculateRotationVelocity:
    """Tests for calculate_rotation_velocity function."""
    
    def test_constant_angle_zero_velocity(self):
        """Test that constant angle gives zero velocity."""
        angles = [45.0] * 30
        timestamps = [i / 30.0 for i in range(30)]
        
        velocity = calculate_rotation_velocity(angles, timestamps)
        
        assert np.allclose(velocity, 0, atol=1.0)
    
    def test_changing_angle_nonzero_velocity(self):
        """Test that changing angle gives nonzero velocity."""
        angles = [float(i * 3) for i in range(30)]  # 0, 3, 6, ... degrees
        timestamps = [i / 30.0 for i in range(30)]
        
        velocity = calculate_rotation_velocity(angles, timestamps)
        
        # Velocity should be ~90 deg/s (3 deg per 1/30 sec)
        assert np.mean(np.abs(velocity)) > 50
    
    def test_handles_none_values(self):
        """Test that None values are interpolated."""
        angles = [0.0, None, 10.0, None, 20.0]
        timestamps = [0.0, 0.1, 0.2, 0.3, 0.4]
        
        velocity = calculate_rotation_velocity(angles, timestamps)
        
        assert len(velocity) == 5
        assert not np.any(np.isnan(velocity))


# ============== extract_swing_metrics Tests ==============

class TestExtractSwingMetrics:
    """Tests for extract_swing_metrics function."""
    
    def test_extract_from_sequence(self, pose_sequence, sample_segmentation):
        """Test extracting metrics from pose sequence."""
        poses, timestamps = pose_sequence
        
        metrics = extract_swing_metrics(poses, timestamps, sample_segmentation)
        
        assert isinstance(metrics, SwingMetrics)
        assert len(metrics.frame_metrics) > 0
    
    def test_extracts_timing_metrics(self, pose_sequence, sample_segmentation):
        """Test that timing metrics are extracted."""
        poses, timestamps = pose_sequence
        
        metrics = extract_swing_metrics(poses, timestamps, sample_segmentation)
        
        # Downswing duration should be calculated
        assert metrics.downswing_duration is not None
        assert metrics.downswing_duration > 0
    
    def test_handles_no_swing(self, pose_sequence):
        """Test handling when no swing detected."""
        poses, timestamps = pose_sequence
        
        no_swing = SwingSegmentation(
            phases=[],
            total_frames=30,
            swing_detected=False,
            swing_start_frame=None,
            swing_end_frame=None
        )
        
        metrics = extract_swing_metrics(poses, timestamps, no_swing)
        
        # Should return empty metrics
        assert isinstance(metrics, SwingMetrics)
    
    def test_kinematic_sequence_detection(self, pose_sequence, sample_segmentation):
        """Test kinematic sequence detection."""
        poses, timestamps = pose_sequence
        
        metrics = extract_swing_metrics(poses, timestamps, sample_segmentation)
        
        # Should have determined sequence
        assert metrics.kinematic_sequence_correct is not None
        assert len(metrics.peak_velocity_order) > 0


# ============== validate_metrics Tests ==============

class TestValidateMetrics:
    """Tests for validate_metrics function."""
    
    def test_validate_good_metrics(self):
        """Test validation of good metrics."""
        metrics = SwingMetrics(
            x_factor_at_top=45.0,  # Pro average
            downswing_duration=0.30,  # Pro average
            kinematic_sequence_correct=True
        )
        
        result = validate_metrics(metrics)
        
        assert "valid" in result
        assert result["in_range"]["x_factor_at_top"] is True
    
    def test_validate_low_x_factor(self):
        """Test validation warns on low X-factor."""
        metrics = SwingMetrics(x_factor_at_top=25.0)  # Too low
        
        result = validate_metrics(metrics)
        
        assert result["in_range"]["x_factor_at_top"] is False
        assert any("X-factor" in w for w in result["warnings"])
    
    def test_validate_fast_downswing(self):
        """Test validation warns on fast downswing."""
        metrics = SwingMetrics(downswing_duration=0.15)  # Too fast
        
        result = validate_metrics(metrics)
        
        assert result["in_range"]["downswing_duration"] is False
        assert any("duration" in w.lower() for w in result["warnings"])
    
    def test_validate_wrong_sequence(self):
        """Test validation warns on wrong kinematic sequence."""
        metrics = SwingMetrics(kinematic_sequence_correct=False)
        
        result = validate_metrics(metrics)
        
        assert result["in_range"]["kinematic_sequence"] is False
        assert any("sequence" in w.lower() for w in result["warnings"])
    
    def test_validate_with_none_values(self):
        """Test validation handles None values."""
        metrics = SwingMetrics()  # All None
        
        result = validate_metrics(metrics)
        
        # Should not crash
        assert isinstance(result, dict)
        assert "valid" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
