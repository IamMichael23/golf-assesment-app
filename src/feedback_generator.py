"""
Stage 6: Feedback Generation
"""
from typing import List, Dict, Optional
from dataclasses import dataclass

from .feature_extractor import SwingMetrics
from .scoring import SwingScore


@dataclass
class FeedbackItem:
    """Single feedback item."""
    category: str  # technique, power, timing, posture
    priority: int  # 1 = high, 2 = medium, 3 = low
    issue: str
    recommendation: str
    drill: Optional[str] = None


@dataclass
class SwingFeedback:
    """Complete swing feedback."""
    summary: str
    items: List[FeedbackItem]
    overall_assessment: str
    improvement_priority: List[str]


# Feedback templates
FEEDBACK_TEMPLATES = {
    "x_factor_low": FeedbackItem(
        category="technique",
        priority=1,
        issue="Limited hip-shoulder separation (X-factor) at top of backswing",
        recommendation="Focus on keeping your lower body stable while rotating your shoulders more. Your hips should turn about 45° while shoulders turn 90°.",
        drill="Hip Resistance Drill: Place a resistance band around your thighs and practice backswings, feeling the tension as you resist hip turn while maximizing shoulder rotation."
    ),
    "x_factor_high": FeedbackItem(
        category="technique",
        priority=2,
        issue="Excessive X-factor may indicate over-rotation",
        recommendation="While good rotation is important, excessive separation can lead to inconsistency. Focus on maintaining connection between arms and body.",
        drill="Towel Drill: Place a small towel under both armpits and swing without dropping it to maintain upper body connection."
    ),
    "kinematic_sequence_wrong": FeedbackItem(
        category="technique",
        priority=1,
        issue="Incorrect kinematic sequence - shoulders leading instead of hips",
        recommendation="The downswing should be initiated by the hips, followed by the torso, then arms. This creates the 'lag' that generates power.",
        drill="Step Drill: Start your downswing by stepping your lead foot toward the target, forcing your lower body to lead."
    ),
    "hip_velocity_low": FeedbackItem(
        category="power",
        priority=1,
        issue="Low hip rotation speed during downswing",
        recommendation="Your power generation starts from the ground up. Focus on pushing off your trail foot and rotating your hips aggressively toward the target.",
        drill="Medicine Ball Throws: Practice rotational throws to develop explosive hip rotation."
    ),
    "downswing_fast": FeedbackItem(
        category="timing",
        priority=2,
        issue="Downswing tempo is too quick",
        recommendation="A rushed downswing often leads to poor contact. Focus on a smooth transition at the top.",
        drill="Pause Drill: Practice swings with a 1-second pause at the top of your backswing."
    ),
    "downswing_slow": FeedbackItem(
        category="timing",
        priority=2,
        issue="Downswing tempo is too slow",
        recommendation="You may be decelerating through impact. Commit to an accelerating downswing.",
        drill="Whoosh Drill: Turn the club upside down and swing, listening for the 'whoosh' to occur after the ball position."
    ),
    "posture_address": FeedbackItem(
        category="posture",
        priority=2,
        issue="Address posture needs adjustment",
        recommendation="Your spine angle at address affects your entire swing plane. Aim for about 35° forward tilt from the hips.",
        drill="Wall Drill: Stand with your backside touching a wall and practice your address position, maintaining hip hinge."
    ),
    "spine_tilt_change": FeedbackItem(
        category="posture",
        priority=1,
        issue="Significant change in spine angle during swing",
        recommendation="Maintaining your spine angle throughout the swing is crucial for consistent contact.",
        drill="Head Cover Drill: Place a head cover between your chin and chest at address and keep it there throughout the swing."
    ),
}


def generate_feedback(
    metrics: SwingMetrics,
    score: SwingScore
) -> SwingFeedback:
    """
    Generate coaching feedback based on metrics and score.
    
    Args:
        metrics: Extracted swing metrics
        score: Swing scoring result
        
    Returns:
        SwingFeedback with actionable recommendations
    """
    items = []
    
    # X-factor feedback
    if metrics.x_factor_at_top is not None:
        if metrics.x_factor_at_top < 35:
            items.append(FEEDBACK_TEMPLATES["x_factor_low"])
        elif metrics.x_factor_at_top > 55:
            items.append(FEEDBACK_TEMPLATES["x_factor_high"])
    
    # Kinematic sequence feedback
    if metrics.kinematic_sequence_correct is False:
        items.append(FEEDBACK_TEMPLATES["kinematic_sequence_wrong"])
    
    # Hip velocity feedback
    if metrics.peak_hip_velocity_pre_impact is not None:
        if metrics.peak_hip_velocity_pre_impact < 280:
            items.append(FEEDBACK_TEMPLATES["hip_velocity_low"])
    
    # Tempo feedback
    if metrics.downswing_duration is not None:
        if metrics.downswing_duration < 0.22:
            items.append(FEEDBACK_TEMPLATES["downswing_fast"])
        elif metrics.downswing_duration > 0.4:
            items.append(FEEDBACK_TEMPLATES["downswing_slow"])
    
    # Posture feedback
    if metrics.spine_tilt_at_address is not None:
        if metrics.spine_tilt_at_address < 25 or metrics.spine_tilt_at_address > 45:
            items.append(FEEDBACK_TEMPLATES["posture_address"])
    
    if metrics.spine_tilt_at_address is not None and metrics.spine_tilt_at_impact is not None:
        tilt_change = abs(metrics.spine_tilt_at_impact - metrics.spine_tilt_at_address)
        if tilt_change > 10:
            items.append(FEEDBACK_TEMPLATES["spine_tilt_change"])
    
    # Sort by priority
    items.sort(key=lambda x: x.priority)
    
    # Generate summary
    if score.overall_score >= 80:
        summary = "Excellent swing mechanics! Focus on consistency and fine-tuning."
    elif score.overall_score >= 60:
        summary = "Good foundation with room for improvement in key areas."
    elif score.overall_score >= 40:
        summary = "Several areas need work. Focus on fundamentals first."
    else:
        summary = "Building blocks needed. Consider lessons to establish proper fundamentals."
    
    # Overall assessment
    if len(items) == 0:
        overall = "Your swing looks solid! Continue practicing for consistency."
    elif len(items) <= 2:
        overall = f"Good swing with {len(items)} area(s) to improve."
    else:
        overall = f"Focus on the top {min(3, len(items))} priorities below for maximum improvement."
    
    # Improvement priority
    priority_order = []
    for item in items[:3]:  # Top 3 priorities
        if item.category not in priority_order:
            priority_order.append(item.category)
    
    return SwingFeedback(
        summary=summary,
        items=items,
        overall_assessment=overall,
        improvement_priority=priority_order
    )


def generate_llm_prompt(
    metrics: SwingMetrics,
    score: SwingScore
) -> str:
    """
    Generate a prompt for LLM-based feedback generation.
    
    This can be used with GPT/Claude for more natural language feedback.
    """
    prompt = f"""You are an expert golf coach analyzing a student's swing. 
Based on the following metrics, provide 2-3 specific, actionable tips.

SWING METRICS:
- X-factor at top of backswing: {metrics.x_factor_at_top or 'N/A'}° (pro average: 45°)
- Peak hip rotation velocity: {metrics.peak_hip_velocity_pre_impact or 'N/A'}°/s (pro average: 350°/s)
- Downswing duration: {metrics.downswing_duration or 'N/A'}s (pro average: 0.30s)
- Kinematic sequence correct: {metrics.kinematic_sequence_correct or 'N/A'} (hips should peak before shoulders)
- Spine tilt at address: {metrics.spine_tilt_at_address or 'N/A'}° (ideal: ~35°)

SCORE SUMMARY:
- Overall: {score.overall_score:.0f}/100
- Technique: {score.technique_score:.0f}/100
- Power: {score.power_score:.0f}/100
- Timing: {score.timing_score:.0f}/100

Strengths: {', '.join(score.strengths) if score.strengths else 'None identified'}
Weaknesses: {', '.join(score.weaknesses) if score.weaknesses else 'None identified'}

Provide feedback in this format:
1. [Issue]: [Specific recommendation] - [Drill to practice]
2. ...
3. ...

Be encouraging but specific. Focus on the most impactful improvements first."""

    return prompt


def format_feedback_text(feedback: SwingFeedback) -> str:
    """Format feedback as readable text."""
    lines = [
        "=" * 50,
        "GOLF SWING ANALYSIS REPORT",
        "=" * 50,
        "",
        f"📊 SUMMARY: {feedback.summary}",
        "",
        f"📝 ASSESSMENT: {feedback.overall_assessment}",
        "",
    ]
    
    if feedback.items:
        lines.append("🎯 IMPROVEMENT AREAS:")
        lines.append("")
        
        for i, item in enumerate(feedback.items, 1):
            priority_emoji = "🔴" if item.priority == 1 else "🟡" if item.priority == 2 else "🟢"
            lines.append(f"{priority_emoji} {i}. [{item.category.upper()}] {item.issue}")
            lines.append(f"   → {item.recommendation}")
            if item.drill:
                lines.append(f"   💪 Drill: {item.drill}")
            lines.append("")
    
    if feedback.improvement_priority:
        lines.append(f"📌 FOCUS ORDER: {' → '.join(feedback.improvement_priority)}")
    
    lines.append("")
    lines.append("=" * 50)
    
    return "\n".join(lines)
