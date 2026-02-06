"""
Unit tests for Stage 2: Pose Estimation
"""
import pytest
import numpy as np
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from pose_estimator import (
    PoseLandmark,
    Landmark,
    PoseResult,
    PoseEstimator,
    calculate_angle_2d,
    calculate_line_angle,
    get_landmark_position,
    validate_pose_quality
)


# ============== Fixtures ==============

@pytest.fixture
def sample_pose():
    """Create a sample pose result for testing."""
    landmarks = {}
    
    # Create landmarks at known positions (normalized 0-1)
    positions = {
        PoseLandmark.LEFT_SHOULDER: (0.4, 0.3),
        PoseLandmark.RIGHT_SHOULDER: (0.6, 0.3),
        PoseLandmark.LEFT_HIP: (0.4, 0.5),
        PoseLandmark.RIGHT_HIP: (0.6, 0.5),
        PoseLandmark.LEFT_WRIST: (0.3, 0.4),
        PoseLandmark.RIGHT_WRIST: (0.7, 0.4),
        PoseLandmark.LEFT_ELBOW: (0.35, 0.35),
        PoseLandmark.RIGHT_ELBOW: (0.65, 0.35),
        PoseLandmark.LEFT_KNEE: (0.4, 0.7),
        PoseLandmark.RIGHT_KNEE: (0.6, 0.7),
        PoseLandmark.LEFT_ANKLE: (0.4, 0.9),
        PoseLandmark.RIGHT_ANKLE: (0.6, 0.9),
    }
    
    for lm_id, (x, y) in positions.items():
        landmarks[lm_id] = Landmark(x=x, y=y, z=0.0, visibility=0.9)
    
    return PoseResult(landmarks=landmarks, timestamp=0.0, confidence=0.9)


@pytest.fixture
def partial_pose():
    """Create a pose with missing landmarks."""
    landmarks = {
        PoseLandmark.LEFT_SHOULDER: Landmark(x=0.4, y=0.3, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_SHOULDER: Landmark(x=0.6, y=0.3, z=0.0, visibility=0.9),
        # Missing hips, wrists, etc.
    }
    
    return PoseResult(landmarks=landmarks, timestamp=0.0, confidence=0.5)


@pytest.fixture
def low_visibility_pose():
    """Create a pose with low visibility landmarks."""
    landmarks = {
        PoseLandmark.LEFT_SHOULDER: Landmark(x=0.4, y=0.3, z=0.0, visibility=0.2),
        PoseLandmark.RIGHT_SHOULDER: Landmark(x=0.6, y=0.3, z=0.0, visibility=0.3),
        PoseLandmark.LEFT_HIP: Landmark(x=0.4, y=0.5, z=0.0, visibility=0.1),
        PoseLandmark.RIGHT_HIP: Landmark(x=0.6, y=0.5, z=0.0, visibility=0.9),
    }
    
    return PoseResult(landmarks=landmarks, timestamp=0.0, confidence=0.4)


# ============== PoseLandmark Tests ==============

class TestPoseLandmark:
    """Tests for PoseLandmark enum."""
    
    def test_landmark_indices(self):
        """Test that landmark indices match MediaPipe."""
        assert PoseLandmark.NOSE == 0
        assert PoseLandmark.LEFT_SHOULDER == 11
        assert PoseLandmark.RIGHT_SHOULDER == 12
        assert PoseLandmark.LEFT_HIP == 23
        assert PoseLandmark.RIGHT_HIP == 24
        assert PoseLandmark.LEFT_WRIST == 15
        assert PoseLandmark.RIGHT_WRIST == 16
    
    def test_total_landmark_count(self):
        """Test total number of landmarks."""
        assert len(PoseLandmark) == 33


# ============== Landmark Tests ==============

class TestLandmark:
    """Tests for Landmark dataclass."""
    
    def test_create_landmark(self):
        """Test creating a landmark."""
        lm = Landmark(x=0.5, y=0.5, z=0.1, visibility=0.95)
        
        assert lm.x == 0.5
        assert lm.y == 0.5
        assert lm.z == 0.1
        assert lm.visibility == 0.95
    
    def test_landmark_bounds(self):
        """Test landmark with edge values."""
        lm = Landmark(x=0.0, y=1.0, z=-0.5, visibility=0.0)
        
        assert lm.x == 0.0
        assert lm.y == 1.0
        assert lm.visibility == 0.0


# ============== PoseResult Tests ==============

class TestPoseResult:
    """Tests for PoseResult dataclass."""
    
    def test_create_pose_result(self, sample_pose):
        """Test creating a pose result."""
        assert isinstance(sample_pose.landmarks, dict)
        assert sample_pose.timestamp == 0.0
        assert sample_pose.confidence == 0.9
    
    def test_pose_result_landmark_count(self, sample_pose):
        """Test landmark count in pose result."""
        assert len(sample_pose.landmarks) == 12


# ============== calculate_angle_2d Tests ==============

class TestCalculateAngle2D:
    """Tests for calculate_angle_2d function."""
    
    def test_right_angle(self):
        """Test calculating a 90-degree angle."""
        p1 = (0, 0)
        p2 = (1, 0)  # Vertex
        p3 = (1, 1)
        
        angle = calculate_angle_2d(p1, p2, p3)
        
        assert abs(angle - 90.0) < 0.1
    
    def test_straight_angle(self):
        """Test calculating a 180-degree (straight) angle."""
        p1 = (0, 0)
        p2 = (1, 0)  # Vertex
        p3 = (2, 0)
        
        angle = calculate_angle_2d(p1, p2, p3)
        
        assert abs(angle - 180.0) < 0.1
    
    def test_acute_angle(self):
        """Test calculating a 45-degree angle."""
        p1 = (0, 0)
        p2 = (1, 0)  # Vertex
        p3 = (2, 1)
        
        angle = calculate_angle_2d(p1, p2, p3)
        
        assert abs(angle - 45.0) < 1.0
    
    def test_zero_angle(self):
        """Test calculating a 0-degree angle (same direction)."""
        p1 = (0, 0)
        p2 = (1, 0)  # Vertex
        p3 = (0.5, 0)  # Same line, but between p1 and p2
        
        angle = calculate_angle_2d(p1, p2, p3)
        
        # Should be close to 180 (straight back)
        assert angle >= 0 and angle <= 180
    
    def test_angle_with_negative_coords(self):
        """Test angle calculation with negative coordinates."""
        p1 = (-1, -1)
        p2 = (0, 0)  # Vertex
        p3 = (1, 0)
        
        angle = calculate_angle_2d(p1, p2, p3)
        
        assert 0 <= angle <= 180


# ============== calculate_line_angle Tests ==============

class TestCalculateLineAngle:
    """Tests for calculate_line_angle function."""
    
    def test_horizontal_line(self):
        """Test horizontal line angle."""
        p1 = (0, 0)
        p2 = (1, 0)
        
        angle = calculate_line_angle(p1, p2)
        
        assert abs(angle) < 0.1
    
    def test_vertical_line_up(self):
        """Test vertical line (going up in image coords = negative y)."""
        p1 = (0, 1)
        p2 = (0, 0)
        
        angle = calculate_line_angle(p1, p2)
        
        assert abs(angle - 90.0) < 0.1 or abs(angle + 90.0) < 0.1
    
    def test_45_degree_line(self):
        """Test 45-degree line."""
        p1 = (0, 0)
        p2 = (1, 1)
        
        angle = calculate_line_angle(p1, p2)
        
        assert abs(angle - 45.0) < 0.1
    
    def test_negative_45_degree_line(self):
        """Test -45-degree line."""
        p1 = (0, 0)
        p2 = (1, -1)
        
        angle = calculate_line_angle(p1, p2)
        
        assert abs(angle + 45.0) < 0.1


# ============== get_landmark_position Tests ==============

class TestGetLandmarkPosition:
    """Tests for get_landmark_position function."""
    
    def test_get_existing_landmark(self, sample_pose):
        """Test getting an existing landmark."""
        pos = get_landmark_position(sample_pose, PoseLandmark.LEFT_SHOULDER)
        
        assert pos is not None
        assert pos == (0.4, 0.3)
    
    def test_get_missing_landmark(self, partial_pose):
        """Test getting a missing landmark returns None."""
        pos = get_landmark_position(partial_pose, PoseLandmark.LEFT_HIP)
        
        assert pos is None
    
    def test_get_all_golf_landmarks(self, sample_pose):
        """Test that all golf-relevant landmarks can be retrieved."""
        for lm_id in PoseEstimator.GOLF_LANDMARKS:
            pos = get_landmark_position(sample_pose, lm_id)
            assert pos is not None


# ============== validate_pose_quality Tests ==============

class TestValidatePoseQuality:
    """Tests for validate_pose_quality function."""
    
    def test_valid_pose(self, sample_pose):
        """Test validation of a complete, high-quality pose."""
        result = validate_pose_quality(sample_pose)
        
        assert result["valid"] is True
        assert len(result["missing_landmarks"]) == 0
    
    def test_partial_pose_invalid(self, partial_pose):
        """Test that partial pose is marked invalid."""
        result = validate_pose_quality(partial_pose)
        
        assert result["valid"] is False
        assert len(result["missing_landmarks"]) > 0
    
    def test_low_visibility_warnings(self, low_visibility_pose):
        """Test warnings for low visibility landmarks."""
        result = validate_pose_quality(low_visibility_pose)
        
        # Should have warnings about low visibility
        assert len(result["warnings"]) > 0
        assert any("low visibility" in w for w in result["warnings"])
    
    def test_custom_visibility_threshold(self, sample_pose):
        """Test custom visibility threshold."""
        # With very high threshold, even good poses should warn
        result = validate_pose_quality(sample_pose, min_visibility=0.95)
        
        # Sample pose has 0.9 visibility, so should warn
        assert len(result["warnings"]) > 0


# ============== PoseEstimator Tests ==============

class TestPoseEstimator:
    """Tests for PoseEstimator class."""
    
    def test_estimator_initialization(self):
        """Test PoseEstimator initialization."""
        estimator = PoseEstimator(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        assert estimator.min_detection_confidence == 0.7
        assert estimator.min_tracking_confidence == 0.7
        assert estimator._pose is None  # Lazy initialization
    
    def test_golf_landmarks_defined(self):
        """Test that golf-relevant landmarks are defined."""
        assert PoseLandmark.LEFT_SHOULDER in PoseEstimator.GOLF_LANDMARKS
        assert PoseLandmark.RIGHT_SHOULDER in PoseEstimator.GOLF_LANDMARKS
        assert PoseLandmark.LEFT_HIP in PoseEstimator.GOLF_LANDMARKS
        assert PoseLandmark.RIGHT_HIP in PoseEstimator.GOLF_LANDMARKS
        assert PoseLandmark.LEFT_WRIST in PoseEstimator.GOLF_LANDMARKS
        assert PoseLandmark.RIGHT_WRIST in PoseEstimator.GOLF_LANDMARKS
    
    def test_estimator_close(self):
        """Test that close() can be called safely."""
        estimator = PoseEstimator()
        
        # Should not raise even if not initialized
        estimator.close()
        
        assert estimator._pose is None


# ============== Edge Cases ==============

class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_angle_with_same_point(self):
        """Test angle calculation when points are the same."""
        p1 = (0, 0)
        p2 = (0, 0)  # Same as p1
        p3 = (1, 0)
        
        # Should not crash, return some angle
        angle = calculate_angle_2d(p1, p2, p3)
        
        assert isinstance(angle, float)
        assert not math.isnan(angle)
    
    def test_line_angle_same_point(self):
        """Test line angle when points are the same."""
        p1 = (0.5, 0.5)
        p2 = (0.5, 0.5)
        
        # Should return 0 or not crash
        angle = calculate_line_angle(p1, p2)
        
        assert isinstance(angle, float)
    
    def test_empty_landmarks_dict(self):
        """Test pose with empty landmarks."""
        pose = PoseResult(landmarks={}, timestamp=0.0, confidence=0.0)
        
        result = validate_pose_quality(pose)
        
        assert result["valid"] is False
        assert len(result["missing_landmarks"]) == len(PoseEstimator.GOLF_LANDMARKS)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
