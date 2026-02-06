"""
Unit tests for Stage 1: Video Ingestion & Frame Extraction
"""
import pytest
import numpy as np
import tempfile
import os
import cv2

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from video_processor import (
    VideoMetadata,
    ExtractedFrames,
    get_video_metadata,
    extract_frames,
    validate_video_quality,
    interpolate_frames
)


# ============== Fixtures ==============

@pytest.fixture
def sample_video_path():
    """Create a temporary test video file."""
    # Create a simple test video
    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, "test_video.mp4")
    
    # Generate test frames
    fps = 30
    duration = 2  # seconds
    width, height = 640, 480
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    
    for i in range(fps * duration):
        # Create a frame with varying color (simulates motion)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = int(255 * i / (fps * duration))  # Blue gradient
        writer.write(frame)
    
    writer.release()
    
    yield video_path
    
    # Cleanup
    os.remove(video_path)
    os.rmdir(temp_dir)


@pytest.fixture
def sample_frames():
    """Create sample frames for testing."""
    frames = [
        np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        for _ in range(30)
    ]
    timestamps = [i / 30.0 for i in range(30)]
    return frames, timestamps


# ============== VideoMetadata Tests ==============

class TestVideoMetadata:
    """Tests for VideoMetadata dataclass."""
    
    def test_create_video_metadata(self):
        """Test creating VideoMetadata."""
        metadata = VideoMetadata(
            fps=30.0,
            frame_count=60,
            width=1920,
            height=1080,
            duration_seconds=2.0
        )
        
        assert metadata.fps == 30.0
        assert metadata.frame_count == 60
        assert metadata.width == 1920
        assert metadata.height == 1080
        assert metadata.duration_seconds == 2.0
    
    def test_metadata_with_zero_fps(self):
        """Test metadata with zero FPS edge case."""
        metadata = VideoMetadata(
            fps=0.0,
            frame_count=0,
            width=640,
            height=480,
            duration_seconds=0.0
        )
        
        assert metadata.fps == 0.0
        assert metadata.duration_seconds == 0.0


# ============== get_video_metadata Tests ==============

class TestGetVideoMetadata:
    """Tests for get_video_metadata function."""
    
    def test_get_metadata_valid_video(self, sample_video_path):
        """Test getting metadata from valid video."""
        metadata = get_video_metadata(sample_video_path)
        
        assert metadata.fps == 30.0
        assert metadata.frame_count == 60
        assert metadata.width == 640
        assert metadata.height == 480
        assert abs(metadata.duration_seconds - 2.0) < 0.1
    
    def test_get_metadata_invalid_path(self):
        """Test getting metadata from non-existent file."""
        with pytest.raises(ValueError, match="Cannot open video"):
            get_video_metadata("/nonexistent/video.mp4")
    
    def test_get_metadata_invalid_file(self, tmp_path):
        """Test getting metadata from non-video file."""
        # Create a text file
        text_file = tmp_path / "not_a_video.txt"
        text_file.write_text("This is not a video")
        
        with pytest.raises(ValueError, match="Cannot open video"):
            get_video_metadata(str(text_file))


# ============== extract_frames Tests ==============

class TestExtractFrames:
    """Tests for extract_frames function."""
    
    def test_extract_all_frames(self, sample_video_path):
        """Test extracting all frames from video."""
        result = extract_frames(sample_video_path)
        
        assert isinstance(result, ExtractedFrames)
        assert len(result.frames) == 60
        assert len(result.timestamps) == 60
        assert result.metadata.fps == 30.0
    
    def test_extract_with_target_fps(self, sample_video_path):
        """Test extracting frames at lower target FPS."""
        result = extract_frames(sample_video_path, target_fps=15)
        
        # Should have roughly half the frames
        assert len(result.frames) < 60
        assert len(result.frames) >= 28  # Allow some tolerance
    
    def test_extract_with_max_frames(self, sample_video_path):
        """Test extracting limited number of frames."""
        result = extract_frames(sample_video_path, max_frames=10)
        
        assert len(result.frames) == 10
        assert len(result.timestamps) == 10
    
    def test_frames_are_rgb(self, sample_video_path):
        """Test that extracted frames are in RGB format."""
        result = extract_frames(sample_video_path, max_frames=1)
        
        frame = result.frames[0]
        assert frame.shape == (480, 640, 3)
        assert frame.dtype == np.uint8
    
    def test_timestamps_are_monotonic(self, sample_video_path):
        """Test that timestamps are monotonically increasing."""
        result = extract_frames(sample_video_path)
        
        for i in range(1, len(result.timestamps)):
            assert result.timestamps[i] > result.timestamps[i-1]
    
    def test_extract_invalid_video(self):
        """Test extracting from invalid video path."""
        with pytest.raises(ValueError, match="Cannot open video"):
            extract_frames("/nonexistent/video.mp4")


# ============== validate_video_quality Tests ==============

class TestValidateVideoQuality:
    """Tests for validate_video_quality function."""
    
    def test_valid_high_quality_video(self):
        """Test validation of high-quality video."""
        metadata = VideoMetadata(
            fps=60.0,
            frame_count=120,
            width=1920,
            height=1080,
            duration_seconds=2.0
        )
        
        result = validate_video_quality(metadata)
        
        assert result["valid"] is True
        assert len(result["errors"]) == 0
    
    def test_low_fps_warning(self):
        """Test warning for low FPS (30-60)."""
        metadata = VideoMetadata(
            fps=30.0,
            frame_count=60,
            width=1920,
            height=1080,
            duration_seconds=2.0
        )
        
        result = validate_video_quality(metadata)
        
        assert result["valid"] is True
        assert any("60+ FPS recommended" in w for w in result["warnings"])
    
    def test_very_low_fps_error(self):
        """Test error for very low FPS (<30)."""
        metadata = VideoMetadata(
            fps=15.0,
            frame_count=30,
            width=1920,
            height=1080,
            duration_seconds=2.0
        )
        
        result = validate_video_quality(metadata)
        
        assert result["valid"] is False
        assert any("FPS too low" in e for e in result["errors"])
    
    def test_video_too_short(self):
        """Test error for video shorter than 0.5s."""
        metadata = VideoMetadata(
            fps=60.0,
            frame_count=15,
            width=1920,
            height=1080,
            duration_seconds=0.25
        )
        
        result = validate_video_quality(metadata)
        
        assert result["valid"] is False
        assert any("too short" in e for e in result["errors"])
    
    def test_video_too_long_warning(self):
        """Test warning for video longer than 2 minutes."""
        metadata = VideoMetadata(
            fps=60.0,
            frame_count=18000,
            width=1920,
            height=1080,
            duration_seconds=300.0
        )
        
        result = validate_video_quality(metadata)
        
        assert result["valid"] is True  # Still valid, just a warning
        assert any("longer than 2 minutes" in w for w in result["warnings"])
    
    def test_low_resolution_warning(self):
        """Test warning for low resolution video."""
        metadata = VideoMetadata(
            fps=60.0,
            frame_count=120,
            width=320,
            height=240,
            duration_seconds=2.0
        )
        
        result = validate_video_quality(metadata)
        
        assert result["valid"] is True
        assert any("Low resolution" in w for w in result["warnings"])


# ============== interpolate_frames Tests ==============

class TestInterpolateFrames:
    """Tests for interpolate_frames function."""
    
    def test_no_interpolation_needed(self, sample_frames):
        """Test when current FPS >= target FPS."""
        frames, timestamps = sample_frames
        
        new_frames, new_timestamps = interpolate_frames(frames, timestamps, target_fps=15)
        
        # Should return original when target is lower
        assert len(new_frames) == len(frames)
    
    def test_interpolation_doubles_frames(self, sample_frames):
        """Test interpolation roughly doubles frame count."""
        frames, timestamps = sample_frames
        
        new_frames, new_timestamps = interpolate_frames(frames, timestamps, target_fps=60)
        
        assert len(new_frames) > len(frames)
        assert len(new_frames) <= len(frames) * 2 + 1
    
    def test_single_frame_no_crash(self):
        """Test that single frame doesn't crash."""
        frames = [np.zeros((480, 640, 3), dtype=np.uint8)]
        timestamps = [0.0]
        
        new_frames, new_timestamps = interpolate_frames(frames, timestamps, target_fps=60)
        
        assert len(new_frames) == 1
    
    def test_interpolated_timestamps_are_even(self, sample_frames):
        """Test that interpolated timestamps are evenly spaced."""
        frames, timestamps = sample_frames
        
        new_frames, new_timestamps = interpolate_frames(frames, timestamps, target_fps=60)
        
        if len(new_timestamps) > 2:
            intervals = np.diff(new_timestamps)
            expected_interval = 1.0 / 60
            assert np.allclose(intervals, expected_interval, rtol=0.01)


# ============== Integration Tests ==============

class TestVideoProcessorIntegration:
    """Integration tests for video processor module."""
    
    def test_full_pipeline(self, sample_video_path):
        """Test complete video processing pipeline."""
        # Get metadata
        metadata = get_video_metadata(sample_video_path)
        
        # Validate quality
        validation = validate_video_quality(metadata)
        assert validation["valid"] is True
        
        # Extract frames
        extracted = extract_frames(sample_video_path)
        
        # Verify consistency
        assert len(extracted.frames) == metadata.frame_count
        assert extracted.metadata.fps == metadata.fps


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
