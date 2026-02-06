"""
Unit tests for Stage 7: Report Generation
"""
import pytest
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from feature_extractor import SwingMetrics
from scoring import SwingScore, score_swing
from feedback_generator import generate_feedback
from phase_detector import PhaseSegment, SwingPhase
from report_generator import (
    SwingReport,
    generate_radar_chart_data,
    generate_phase_timeline,
    generate_report,
    report_to_json,
    report_to_html,
    report_to_svg_card
)


# ============== Fixtures ==============

@pytest.fixture
def sample_metrics():
    """Create sample swing metrics."""
    return SwingMetrics(
        x_factor_at_top=45.0,
        peak_hip_velocity_pre_impact=350.0,
        downswing_duration=0.30,
        total_swing_duration=1.0,
        kinematic_sequence_correct=True,
    )


@pytest.fixture
def sample_score(sample_metrics):
    """Generate sample score."""
    return score_swing(sample_metrics)


@pytest.fixture
def sample_feedback(sample_metrics, sample_score):
    """Generate sample feedback."""
    return generate_feedback(sample_metrics, sample_score)


@pytest.fixture
def sample_phases():
    """Create sample phase segments."""
    return [
        PhaseSegment(SwingPhase.ADDRESS, 0, 10, 0.0, 0.33, 0.9),
        PhaseSegment(SwingPhase.BACKSWING, 10, 20, 0.33, 0.66, 0.9),
        PhaseSegment(SwingPhase.DOWNSWING, 20, 25, 0.66, 0.83, 0.9),
        PhaseSegment(SwingPhase.FOLLOW_THROUGH, 25, 30, 0.83, 1.0, 0.9),
    ]


# ============== SwingReport Tests ==============

class TestSwingReport:
    """Tests for SwingReport dataclass."""
    
    def test_create_swing_report(self):
        """Test creating a swing report."""
        report = SwingReport(
            report_id="test_001",
            generated_at="2024-01-15T12:00:00",
            player_name="Test Player",
            metrics={},
            score={},
            feedback={},
            radar_chart_data={},
            phase_timeline=[]
        )
        
        assert report.report_id == "test_001"
        assert report.player_name == "Test Player"


# ============== generate_radar_chart_data Tests ==============

class TestGenerateRadarChartData:
    """Tests for generate_radar_chart_data function."""
    
    def test_radar_data_has_labels(self, sample_score):
        """Test that radar data includes labels."""
        data = generate_radar_chart_data(sample_score)
        
        assert "labels" in data
        assert len(data["labels"]) == 4
        assert "Technique" in data["labels"]
        assert "Power" in data["labels"]
    
    def test_radar_data_has_values(self, sample_score):
        """Test that radar data includes values."""
        data = generate_radar_chart_data(sample_score)
        
        assert "values" in data
        assert len(data["values"]) == 4
    
    def test_radar_values_match_scores(self, sample_score):
        """Test that radar values match score components."""
        data = generate_radar_chart_data(sample_score)
        
        assert sample_score.technique_score in data["values"]
        assert sample_score.power_score in data["values"]
    
    def test_radar_has_max_value(self, sample_score):
        """Test that radar data includes max value."""
        data = generate_radar_chart_data(sample_score)
        
        assert "max_value" in data
        assert data["max_value"] == 100


# ============== generate_phase_timeline Tests ==============

class TestGeneratePhaseTimeline:
    """Tests for generate_phase_timeline function."""
    
    def test_timeline_matches_phases(self, sample_phases):
        """Test that timeline matches input phases."""
        timeline = generate_phase_timeline(sample_phases, total_duration=1.0)
        
        assert len(timeline) == len(sample_phases)
    
    def test_timeline_has_required_fields(self, sample_phases):
        """Test that timeline entries have required fields."""
        timeline = generate_phase_timeline(sample_phases, total_duration=1.0)
        
        for entry in timeline:
            assert "phase" in entry
            assert "start_time" in entry
            assert "end_time" in entry
            assert "duration" in entry
            assert "percentage" in entry
    
    def test_timeline_percentages_sum_to_100(self, sample_phases):
        """Test that phase percentages roughly sum to 100."""
        timeline = generate_phase_timeline(sample_phases, total_duration=1.0)
        
        total_percentage = sum(entry["percentage"] for entry in timeline)
        
        assert 95 < total_percentage <= 105  # Allow small rounding errors
    
    def test_empty_phases_empty_timeline(self):
        """Test that empty phases give empty timeline."""
        timeline = generate_phase_timeline([], total_duration=1.0)
        
        assert len(timeline) == 0


# ============== generate_report Tests ==============

class TestGenerateReport:
    """Tests for generate_report function."""
    
    def test_generate_basic_report(self, sample_metrics, sample_score, sample_feedback):
        """Test generating a basic report."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        assert isinstance(report, SwingReport)
        assert report.report_id is not None
        assert report.generated_at is not None
    
    def test_report_includes_metrics(self, sample_metrics, sample_score, sample_feedback):
        """Test that report includes metrics."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        assert "x_factor_at_top" in report.metrics
        assert report.metrics["x_factor_at_top"] == 45.0
    
    def test_report_includes_score(self, sample_metrics, sample_score, sample_feedback):
        """Test that report includes score."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        assert "overall_score" in report.score
        assert "technique_score" in report.score
    
    def test_report_includes_feedback(self, sample_metrics, sample_score, sample_feedback):
        """Test that report includes feedback."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        assert "summary" in report.feedback
        assert "items" in report.feedback
    
    def test_report_with_player_name(self, sample_metrics, sample_score, sample_feedback):
        """Test report with player name."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback,
            player_name="John Doe"
        )
        
        assert report.player_name == "John Doe"
    
    def test_report_with_custom_id(self, sample_metrics, sample_score, sample_feedback):
        """Test report with custom ID."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback,
            report_id="custom_123"
        )
        
        assert report.report_id == "custom_123"
    
    def test_report_with_phases(self, sample_metrics, sample_score, sample_feedback, sample_phases):
        """Test report with phase data."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback,
            phases=sample_phases
        )
        
        assert len(report.phase_timeline) > 0
    
    def test_report_radar_chart_populated(self, sample_metrics, sample_score, sample_feedback):
        """Test that radar chart data is populated."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        assert "labels" in report.radar_chart_data
        assert "values" in report.radar_chart_data


# ============== report_to_json Tests ==============

class TestReportToJson:
    """Tests for report_to_json function."""
    
    def test_valid_json_output(self, sample_metrics, sample_score, sample_feedback):
        """Test that output is valid JSON."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        json_str = report_to_json(report)
        
        # Should not raise
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)
    
    def test_json_includes_all_fields(self, sample_metrics, sample_score, sample_feedback):
        """Test that JSON includes all report fields."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        json_str = report_to_json(report)
        parsed = json.loads(json_str)
        
        assert "report_id" in parsed
        assert "metrics" in parsed
        assert "score" in parsed
        assert "feedback" in parsed
    
    def test_json_is_formatted(self, sample_metrics, sample_score, sample_feedback):
        """Test that JSON is formatted with indentation."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        json_str = report_to_json(report)
        
        # Formatted JSON should have newlines
        assert "\n" in json_str


# ============== report_to_html Tests ==============

class TestReportToHtml:
    """Tests for report_to_html function."""
    
    def test_valid_html_output(self, sample_metrics, sample_score, sample_feedback):
        """Test that output is valid HTML."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        html = report_to_html(report)
        
        assert html.startswith("<!DOCTYPE html>")
        assert "</html>" in html
    
    def test_html_includes_score(self, sample_metrics, sample_score, sample_feedback):
        """Test that HTML includes score."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        html = report_to_html(report)
        
        # Score should be visible in HTML
        assert str(int(sample_score.overall_score)) in html
    
    def test_html_includes_title(self, sample_metrics, sample_score, sample_feedback):
        """Test that HTML includes title."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        html = report_to_html(report)
        
        assert "Golf Swing Analysis" in html
    
    def test_html_includes_player_name(self, sample_metrics, sample_score, sample_feedback):
        """Test that HTML includes player name when provided."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback,
            player_name="Tiger Woods"
        )
        
        html = report_to_html(report)
        
        assert "Tiger Woods" in html
    
    def test_html_has_styling(self, sample_metrics, sample_score, sample_feedback):
        """Test that HTML has CSS styling."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        html = report_to_html(report)
        
        assert "<style>" in html
        assert "font-family" in html


# ============== report_to_svg_card Tests ==============

class TestReportToSvgCard:
    """Tests for report_to_svg_card function."""
    
    def test_valid_svg_output(self, sample_metrics, sample_score, sample_feedback):
        """Test that output is valid SVG."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        svg = report_to_svg_card(report)
        
        assert svg.startswith("<?xml")
        assert "<svg" in svg
        assert "</svg>" in svg
    
    def test_svg_has_correct_dimensions(self, sample_metrics, sample_score, sample_feedback):
        """Test that SVG has correct dimensions."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        svg = report_to_svg_card(report, width=800, height=1200)
        
        assert 'width="800"' in svg
        assert 'height="1200"' in svg
    
    def test_svg_includes_score(self, sample_metrics, sample_score, sample_feedback):
        """Test that SVG includes score."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        svg = report_to_svg_card(report)
        
        # Score should appear in SVG
        score_str = f"{sample_score.overall_score:.0f}"
        assert score_str in svg
    
    def test_svg_has_radar_chart(self, sample_metrics, sample_score, sample_feedback):
        """Test that SVG has radar chart polygon."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        svg = report_to_svg_card(report)
        
        assert "<polygon" in svg
    
    def test_svg_has_gradient_background(self, sample_metrics, sample_score, sample_feedback):
        """Test that SVG has gradient background."""
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback
        )
        
        svg = report_to_svg_card(report)
        
        assert "linearGradient" in svg


# ============== Integration Tests ==============

class TestReportIntegration:
    """Integration tests for report generation."""
    
    def test_full_report_pipeline(self, sample_metrics, sample_score, sample_feedback, sample_phases):
        """Test complete report generation pipeline."""
        # Generate report
        report = generate_report(
            metrics=sample_metrics,
            score=sample_score,
            feedback=sample_feedback,
            phases=sample_phases,
            player_name="Test Player"
        )
        
        # Convert to all formats
        json_str = report_to_json(report)
        html_str = report_to_html(report)
        svg_str = report_to_svg_card(report)
        
        # All should be non-empty
        assert len(json_str) > 100
        assert len(html_str) > 500
        assert len(svg_str) > 500
    
    def test_report_from_empty_metrics(self):
        """Test report generation from empty metrics."""
        metrics = SwingMetrics()
        score = score_swing(metrics)
        feedback = generate_feedback(metrics, score)
        
        report = generate_report(
            metrics=metrics,
            score=score,
            feedback=feedback
        )
        
        # Should not crash
        assert report is not None
        
        # Should produce valid outputs
        json_str = report_to_json(report)
        html_str = report_to_html(report)
        
        assert len(json_str) > 0
        assert len(html_str) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
