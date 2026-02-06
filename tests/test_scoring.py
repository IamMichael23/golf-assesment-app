"""
Unit tests for Stage 5: Scoring Model
"""
import pytest
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from feature_extractor import SwingMetrics
from scoring import (
    ProBenchmarks,
    SwingScore,
    normalize_metric,
    score_from_z,
    calculate_euclidean_distance,
    score_swing,
    score_to_handicap_estimate,
    compare_to_pro
)


# ============== Fixtures ==============

@pytest.fixture
def pro_metrics():
    """Create metrics matching pro benchmarks."""
    return SwingMetrics(
        x_factor_at_top=45.0,
        peak_hip_velocity_pre_impact=350.0,
        hip_velocity_at_impact=280.0,
        peak_shoulder_velocity_post_impact=320.0,
        downswing_duration=0.30,
        spine_tilt_at_address=35.0,
        kinematic_sequence_correct=True,
        peak_velocity_order=["pelvis", "shoulders"]
    )


@pytest.fixture
def amateur_metrics():
    """Create metrics typical of amateur golfer."""
    return SwingMetrics(
        x_factor_at_top=30.0,  # Low X-factor
        peak_hip_velocity_pre_impact=250.0,  # Slow hips
        hip_velocity_at_impact=200.0,
        peak_shoulder_velocity_post_impact=280.0,
        downswing_duration=0.40,  # Too slow
        spine_tilt_at_address=25.0,  # Different posture
        kinematic_sequence_correct=False,  # Wrong sequence
        peak_velocity_order=["shoulders", "pelvis"]
    )


@pytest.fixture
def partial_metrics():
    """Create metrics with some values missing."""
    return SwingMetrics(
        x_factor_at_top=40.0,
        downswing_duration=0.28,
        # Other metrics are None
    )


# ============== ProBenchmarks Tests ==============

class TestProBenchmarks:
    """Tests for ProBenchmarks dataclass."""
    
    def test_default_benchmarks(self):
        """Test default benchmark values."""
        benchmarks = ProBenchmarks()
        
        assert benchmarks.x_factor_at_top_mean == 45.0
        assert benchmarks.peak_hip_velocity_mean == 350.0
        assert benchmarks.downswing_duration_mean == 0.30
    
    def test_custom_benchmarks(self):
        """Test custom benchmark values."""
        benchmarks = ProBenchmarks(
            x_factor_at_top_mean=50.0,
            peak_hip_velocity_mean=400.0
        )
        
        assert benchmarks.x_factor_at_top_mean == 50.0
        assert benchmarks.peak_hip_velocity_mean == 400.0


# ============== normalize_metric Tests ==============

class TestNormalizeMetric:
    """Tests for normalize_metric function."""
    
    def test_at_mean_returns_zero(self):
        """Test that value at mean returns z-score of 0."""
        z = normalize_metric(45.0, mean=45.0, std=5.0)
        
        assert abs(z) < 0.001
    
    def test_one_std_above(self):
        """Test value one std above mean."""
        z = normalize_metric(50.0, mean=45.0, std=5.0)
        
        assert abs(z - 1.0) < 0.001
    
    def test_one_std_below(self):
        """Test value one std below mean."""
        z = normalize_metric(40.0, mean=45.0, std=5.0)
        
        assert abs(z + 1.0) < 0.001
    
    def test_handles_zero_std(self):
        """Test handling of zero std (edge case)."""
        z = normalize_metric(45.0, mean=45.0, std=0.0)
        
        # Should not crash, return some value
        assert isinstance(z, float)


# ============== score_from_z Tests ==============

class TestScoreFromZ:
    """Tests for score_from_z function."""
    
    def test_z_zero_gives_100(self):
        """Test that z=0 (at pro average) gives score of 100."""
        score = score_from_z(0.0)
        
        assert abs(score - 100.0) < 0.1
    
    def test_z_max_gives_zero(self):
        """Test that z=max gives score of 0."""
        score = score_from_z(3.0, max_z=3.0)
        
        assert abs(score) < 0.1
    
    def test_intermediate_z(self):
        """Test intermediate z-scores."""
        score = score_from_z(1.5, max_z=3.0)
        
        assert 40 < score < 60  # Should be around 50
    
    def test_negative_z_same_as_positive(self):
        """Test that negative z-score gives same result as positive."""
        score_pos = score_from_z(1.0)
        score_neg = score_from_z(-1.0)
        
        assert abs(score_pos - score_neg) < 0.1
    
    def test_score_clamped_to_100(self):
        """Test that score doesn't exceed 100."""
        score = score_from_z(-1.0)  # Better than average
        
        assert score <= 100


# ============== calculate_euclidean_distance Tests ==============

class TestCalculateEuclideanDistance:
    """Tests for calculate_euclidean_distance function."""
    
    def test_pro_metrics_near_zero(self, pro_metrics):
        """Test that pro metrics have low distance."""
        metrics_dict = {
            "x_factor_at_top": pro_metrics.x_factor_at_top,
            "peak_hip_velocity": pro_metrics.peak_hip_velocity_pre_impact,
            "downswing_duration": pro_metrics.downswing_duration,
        }
        
        distance = calculate_euclidean_distance(metrics_dict, ProBenchmarks())
        
        assert distance < 1.0  # Should be very close to pro
    
    def test_amateur_metrics_higher_distance(self, amateur_metrics):
        """Test that amateur metrics have higher distance."""
        metrics_dict = {
            "x_factor_at_top": amateur_metrics.x_factor_at_top,
            "peak_hip_velocity": amateur_metrics.peak_hip_velocity_pre_impact,
            "downswing_duration": amateur_metrics.downswing_duration,
        }
        
        distance = calculate_euclidean_distance(metrics_dict, ProBenchmarks())
        
        assert distance > 2.0  # Should be farther from pro
    
    def test_empty_metrics_returns_inf(self):
        """Test that empty metrics return infinity."""
        metrics_dict = {}
        
        distance = calculate_euclidean_distance(metrics_dict, ProBenchmarks())
        
        assert distance == float('inf')


# ============== score_swing Tests ==============

class TestScoreSwing:
    """Tests for score_swing function."""
    
    def test_pro_metrics_high_score(self, pro_metrics):
        """Test that pro metrics get high score."""
        score = score_swing(pro_metrics)
        
        assert score.overall_score > 80
        assert score.technique_score > 80
        assert score.power_score > 80
    
    def test_amateur_metrics_lower_score(self, amateur_metrics):
        """Test that amateur metrics get lower score."""
        score = score_swing(amateur_metrics)
        
        assert score.overall_score < 70
    
    def test_score_has_all_components(self, pro_metrics):
        """Test that score includes all components."""
        score = score_swing(pro_metrics)
        
        assert isinstance(score.overall_score, float)
        assert isinstance(score.technique_score, float)
        assert isinstance(score.power_score, float)
        assert isinstance(score.timing_score, float)
        assert isinstance(score.posture_score, float)
    
    def test_score_has_metric_breakdown(self, pro_metrics):
        """Test that score includes metric breakdown."""
        score = score_swing(pro_metrics)
        
        assert len(score.metric_scores) > 0
    
    def test_identifies_strengths(self, pro_metrics):
        """Test that strengths are identified."""
        score = score_swing(pro_metrics)
        
        assert len(score.strengths) > 0
    
    def test_identifies_weaknesses(self, amateur_metrics):
        """Test that weaknesses are identified."""
        score = score_swing(amateur_metrics)
        
        assert len(score.weaknesses) > 0
    
    def test_partial_metrics_handled(self, partial_metrics):
        """Test that partial metrics are handled."""
        score = score_swing(partial_metrics)
        
        assert isinstance(score.overall_score, float)
        assert score.confidence < 1.0  # Lower confidence due to missing data
    
    def test_empty_metrics_handled(self):
        """Test handling of empty metrics."""
        metrics = SwingMetrics()
        
        score = score_swing(metrics)
        
        # Should not crash, return some score
        assert isinstance(score.overall_score, float)
    
    def test_scores_in_range(self, pro_metrics):
        """Test that all scores are in valid range [0, 100]."""
        score = score_swing(pro_metrics)
        
        assert 0 <= score.overall_score <= 100
        assert 0 <= score.technique_score <= 100
        assert 0 <= score.power_score <= 100
        assert 0 <= score.timing_score <= 100
        assert 0 <= score.posture_score <= 100
    
    def test_custom_benchmarks(self, pro_metrics):
        """Test scoring with custom benchmarks."""
        custom_benchmarks = ProBenchmarks(
            x_factor_at_top_mean=50.0,  # Higher expectation
        )
        
        score_default = score_swing(pro_metrics)
        score_custom = score_swing(pro_metrics, benchmarks=custom_benchmarks)
        
        # Custom benchmarks with higher expectation should lower score
        assert score_custom.technique_score < score_default.technique_score


# ============== score_to_handicap_estimate Tests ==============

class TestScoreToHandicapEstimate:
    """Tests for score_to_handicap_estimate function."""
    
    def test_high_score_low_handicap(self):
        """Test that high score gives low handicap."""
        handicap = score_to_handicap_estimate(100)
        
        assert handicap < 5
    
    def test_medium_score_medium_handicap(self):
        """Test that medium score gives medium handicap."""
        handicap = score_to_handicap_estimate(70)
        
        assert 10 < handicap < 20
    
    def test_low_score_high_handicap(self):
        """Test that low score gives high handicap."""
        handicap = score_to_handicap_estimate(40)
        
        assert handicap > 25
    
    def test_handicap_in_valid_range(self):
        """Test that handicap is in valid range [0, 36]."""
        for score in [0, 25, 50, 75, 100]:
            handicap = score_to_handicap_estimate(score)
            
            assert 0 <= handicap <= 36


# ============== compare_to_pro Tests ==============

class TestCompareToPro:
    """Tests for compare_to_pro function."""
    
    def test_pro_metrics_near_zero_diff(self, pro_metrics):
        """Test that pro metrics have near-zero difference."""
        comparison = compare_to_pro(pro_metrics)
        
        for key, diff in comparison.items():
            assert abs(diff) < 15  # Within 15% of pro
    
    def test_amateur_metrics_larger_diff(self, amateur_metrics):
        """Test that amateur metrics have larger differences."""
        comparison = compare_to_pro(amateur_metrics)
        
        # At least some metrics should have significant difference
        assert any(abs(diff) > 10 for diff in comparison.values())
    
    def test_comparison_includes_key_metrics(self, pro_metrics):
        """Test that comparison includes key metrics."""
        comparison = compare_to_pro(pro_metrics)
        
        assert "x_factor" in comparison
        assert "hip_velocity" in comparison


# ============== Integration Tests ==============

class TestScoringIntegration:
    """Integration tests for scoring module."""
    
    def test_full_scoring_pipeline(self, pro_metrics):
        """Test complete scoring pipeline."""
        # Score the swing
        score = score_swing(pro_metrics)
        
        # Estimate handicap
        handicap = score_to_handicap_estimate(score.overall_score)
        
        # Compare to pro
        comparison = compare_to_pro(pro_metrics)
        
        # All should work together
        assert score.overall_score > 0
        assert handicap >= 0
        assert len(comparison) > 0
    
    def test_scoring_is_deterministic(self, pro_metrics):
        """Test that scoring is deterministic."""
        score1 = score_swing(pro_metrics)
        score2 = score_swing(pro_metrics)
        
        assert score1.overall_score == score2.overall_score
        assert score1.technique_score == score2.technique_score


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
