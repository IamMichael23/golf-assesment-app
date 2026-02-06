"""
Unit tests for Stage 6: Feedback Generation
"""
import pytest
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from feature_extractor import SwingMetrics
from scoring import SwingScore, score_swing
from feedback_generator import (
    FeedbackItem,
    SwingFeedback,
    FEEDBACK_TEMPLATES,
    generate_feedback,
    generate_llm_prompt,
    format_feedback_text
)


# ============== Fixtures ==============

@pytest.fixture
def pro_metrics():
    """Create metrics matching pro benchmarks."""
    return SwingMetrics(
        x_factor_at_top=45.0,
        peak_hip_velocity_pre_impact=350.0,
        downswing_duration=0.30,
        spine_tilt_at_address=35.0,
        spine_tilt_at_impact=37.0,
        kinematic_sequence_correct=True,
    )


@pytest.fixture
def amateur_metrics():
    """Create metrics with multiple issues."""
    return SwingMetrics(
        x_factor_at_top=28.0,  # Low X-factor
        peak_hip_velocity_pre_impact=250.0,  # Low velocity
        downswing_duration=0.45,  # Too slow
        spine_tilt_at_address=50.0,  # Bad posture
        spine_tilt_at_impact=35.0,  # Big change
        kinematic_sequence_correct=False,  # Wrong sequence
    )


@pytest.fixture
def pro_score(pro_metrics):
    """Generate score for pro metrics."""
    return score_swing(pro_metrics)


@pytest.fixture
def amateur_score(amateur_metrics):
    """Generate score for amateur metrics."""
    return score_swing(amateur_metrics)


# ============== FeedbackItem Tests ==============

class TestFeedbackItem:
    """Tests for FeedbackItem dataclass."""
    
    def test_create_feedback_item(self):
        """Test creating a feedback item."""
        item = FeedbackItem(
            category="technique",
            priority=1,
            issue="Test issue",
            recommendation="Test recommendation",
            drill="Test drill"
        )
        
        assert item.category == "technique"
        assert item.priority == 1
        assert item.issue == "Test issue"
        assert item.drill == "Test drill"
    
    def test_feedback_item_optional_drill(self):
        """Test feedback item with no drill."""
        item = FeedbackItem(
            category="power",
            priority=2,
            issue="Test issue",
            recommendation="Test recommendation"
        )
        
        assert item.drill is None


# ============== SwingFeedback Tests ==============

class TestSwingFeedback:
    """Tests for SwingFeedback dataclass."""
    
    def test_create_swing_feedback(self):
        """Test creating swing feedback."""
        feedback = SwingFeedback(
            summary="Good swing",
            items=[],
            overall_assessment="Keep practicing",
            improvement_priority=["technique"]
        )
        
        assert feedback.summary == "Good swing"
        assert len(feedback.items) == 0
        assert feedback.improvement_priority == ["technique"]


# ============== FEEDBACK_TEMPLATES Tests ==============

class TestFeedbackTemplates:
    """Tests for feedback templates."""
    
    def test_templates_exist(self):
        """Test that required templates exist."""
        required_templates = [
            "x_factor_low",
            "kinematic_sequence_wrong",
            "hip_velocity_low",
            "downswing_fast",
            "downswing_slow",
        ]
        
        for template_name in required_templates:
            assert template_name in FEEDBACK_TEMPLATES
    
    def test_templates_have_required_fields(self):
        """Test that templates have all required fields."""
        for name, template in FEEDBACK_TEMPLATES.items():
            assert isinstance(template, FeedbackItem)
            assert template.category in ["technique", "power", "timing", "posture"]
            assert template.priority in [1, 2, 3]
            assert len(template.issue) > 0
            assert len(template.recommendation) > 0
    
    def test_templates_have_drills(self):
        """Test that most templates have drills."""
        templates_with_drills = sum(
            1 for t in FEEDBACK_TEMPLATES.values() if t.drill
        )
        
        assert templates_with_drills >= len(FEEDBACK_TEMPLATES) * 0.8


# ============== generate_feedback Tests ==============

class TestGenerateFeedback:
    """Tests for generate_feedback function."""
    
    def test_pro_metrics_minimal_feedback(self, pro_metrics, pro_score):
        """Test that pro metrics get minimal feedback items."""
        feedback = generate_feedback(pro_metrics, pro_score)
        
        assert isinstance(feedback, SwingFeedback)
        assert len(feedback.items) <= 2  # Few or no issues
    
    def test_amateur_metrics_more_feedback(self, amateur_metrics, amateur_score):
        """Test that amateur metrics get more feedback items."""
        feedback = generate_feedback(amateur_metrics, amateur_score)
        
        assert len(feedback.items) >= 2  # Multiple issues identified
    
    def test_feedback_has_summary(self, pro_metrics, pro_score):
        """Test that feedback includes summary."""
        feedback = generate_feedback(pro_metrics, pro_score)
        
        assert len(feedback.summary) > 0
    
    def test_feedback_has_assessment(self, pro_metrics, pro_score):
        """Test that feedback includes assessment."""
        feedback = generate_feedback(pro_metrics, pro_score)
        
        assert len(feedback.overall_assessment) > 0
    
    def test_low_x_factor_generates_feedback(self):
        """Test that low X-factor generates specific feedback."""
        metrics = SwingMetrics(x_factor_at_top=25.0)
        score = score_swing(metrics)
        
        feedback = generate_feedback(metrics, score)
        
        # Should have X-factor feedback
        assert any("x-factor" in item.issue.lower() or "separation" in item.issue.lower() 
                   for item in feedback.items)
    
    def test_wrong_sequence_generates_feedback(self):
        """Test that wrong kinematic sequence generates feedback."""
        metrics = SwingMetrics(kinematic_sequence_correct=False)
        score = score_swing(metrics)
        
        feedback = generate_feedback(metrics, score)
        
        # Should have sequence feedback
        assert any("sequence" in item.issue.lower() for item in feedback.items)
    
    def test_slow_downswing_generates_feedback(self):
        """Test that slow downswing generates feedback."""
        metrics = SwingMetrics(downswing_duration=0.5)
        score = score_swing(metrics)
        
        feedback = generate_feedback(metrics, score)
        
        # Should have tempo feedback
        assert any("slow" in item.issue.lower() or "tempo" in item.issue.lower()
                   for item in feedback.items)
    
    def test_feedback_items_sorted_by_priority(self, amateur_metrics, amateur_score):
        """Test that feedback items are sorted by priority."""
        feedback = generate_feedback(amateur_metrics, amateur_score)
        
        if len(feedback.items) >= 2:
            priorities = [item.priority for item in feedback.items]
            assert priorities == sorted(priorities)
    
    def test_improvement_priority_populated(self, amateur_metrics, amateur_score):
        """Test that improvement priority is populated."""
        feedback = generate_feedback(amateur_metrics, amateur_score)
        
        if len(feedback.items) > 0:
            assert len(feedback.improvement_priority) > 0


# ============== generate_llm_prompt Tests ==============

class TestGenerateLLMPrompt:
    """Tests for generate_llm_prompt function."""
    
    def test_prompt_includes_metrics(self, pro_metrics, pro_score):
        """Test that prompt includes metric values."""
        prompt = generate_llm_prompt(pro_metrics, pro_score)
        
        assert "45" in prompt  # X-factor value
        assert "350" in prompt  # Hip velocity value
    
    def test_prompt_includes_scores(self, pro_metrics, pro_score):
        """Test that prompt includes scores."""
        prompt = generate_llm_prompt(pro_metrics, pro_score)
        
        assert "Overall" in prompt
        assert "Technique" in prompt
    
    def test_prompt_includes_context(self, pro_metrics, pro_score):
        """Test that prompt includes coaching context."""
        prompt = generate_llm_prompt(pro_metrics, pro_score)
        
        assert "golf coach" in prompt.lower()
        assert "feedback" in prompt.lower() or "tip" in prompt.lower()
    
    def test_prompt_handles_none_values(self):
        """Test that prompt handles None metric values."""
        metrics = SwingMetrics()  # All None
        score = score_swing(metrics)
        
        prompt = generate_llm_prompt(metrics, score)
        
        assert "N/A" in prompt
    
    def test_prompt_includes_strengths_weaknesses(self, amateur_metrics, amateur_score):
        """Test that prompt includes strengths and weaknesses."""
        prompt = generate_llm_prompt(amateur_metrics, amateur_score)
        
        assert "Strengths" in prompt
        assert "Weaknesses" in prompt


# ============== format_feedback_text Tests ==============

class TestFormatFeedbackText:
    """Tests for format_feedback_text function."""
    
    def test_formatted_text_includes_summary(self, pro_metrics, pro_score):
        """Test that formatted text includes summary."""
        feedback = generate_feedback(pro_metrics, pro_score)
        text = format_feedback_text(feedback)
        
        assert "SUMMARY" in text
        assert feedback.summary in text
    
    def test_formatted_text_includes_assessment(self, pro_metrics, pro_score):
        """Test that formatted text includes assessment."""
        feedback = generate_feedback(pro_metrics, pro_score)
        text = format_feedback_text(feedback)
        
        assert "ASSESSMENT" in text
    
    def test_formatted_text_includes_items(self, amateur_metrics, amateur_score):
        """Test that formatted text includes feedback items."""
        feedback = generate_feedback(amateur_metrics, amateur_score)
        text = format_feedback_text(feedback)
        
        if len(feedback.items) > 0:
            assert "IMPROVEMENT" in text
            # Check that at least one issue is mentioned
            assert any(item.issue in text for item in feedback.items[:3])
    
    def test_formatted_text_includes_emojis(self, amateur_metrics, amateur_score):
        """Test that formatted text includes priority emojis."""
        feedback = generate_feedback(amateur_metrics, amateur_score)
        text = format_feedback_text(feedback)
        
        if len(feedback.items) > 0:
            # Should have priority indicators
            assert "🔴" in text or "🟡" in text or "🟢" in text
    
    def test_formatted_text_includes_drills(self, amateur_metrics, amateur_score):
        """Test that formatted text includes drills."""
        feedback = generate_feedback(amateur_metrics, amateur_score)
        text = format_feedback_text(feedback)
        
        if len(feedback.items) > 0 and any(item.drill for item in feedback.items):
            assert "Drill" in text


# ============== Edge Cases ==============

class TestFeedbackEdgeCases:
    """Tests for edge cases in feedback generation."""
    
    def test_empty_metrics_handled(self):
        """Test feedback generation with empty metrics."""
        metrics = SwingMetrics()
        score = score_swing(metrics)
        
        feedback = generate_feedback(metrics, score)
        
        # Should not crash
        assert isinstance(feedback, SwingFeedback)
    
    def test_extreme_values_handled(self):
        """Test feedback with extreme metric values."""
        metrics = SwingMetrics(
            x_factor_at_top=0.0,  # Extremely low
            downswing_duration=2.0,  # Extremely slow
        )
        score = score_swing(metrics)
        
        feedback = generate_feedback(metrics, score)
        
        # Should generate feedback, not crash
        assert len(feedback.items) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
