"""
Stage 7: Report Generation
"""
import json
from typing import Dict, Optional, List
from dataclasses import dataclass, asdict
from datetime import datetime

from .feature_extractor import SwingMetrics
from .scoring import SwingScore
from .feedback_generator import SwingFeedback, format_feedback_text


@dataclass
class SwingReport:
    """Complete swing analysis report."""
    # Metadata
    report_id: str
    generated_at: str
    player_name: Optional[str]
    
    # Analysis results
    metrics: Dict
    score: Dict
    feedback: Dict
    
    # Visualization data
    radar_chart_data: Dict
    phase_timeline: List[Dict]


def generate_radar_chart_data(score: SwingScore) -> Dict:
    """
    Generate data for radar chart visualization.
    """
    return {
        "labels": ["Technique", "Power", "Timing", "Posture"],
        "values": [
            score.technique_score,
            score.power_score,
            score.timing_score,
            score.posture_score
        ],
        "max_value": 100
    }


def generate_phase_timeline(
    phases: List,  # List of PhaseSegment
    total_duration: float
) -> List[Dict]:
    """
    Generate timeline data for phase visualization.
    """
    timeline = []
    
    for phase in phases:
        timeline.append({
            "phase": phase.phase.value,
            "start_time": phase.start_time,
            "end_time": phase.end_time,
            "duration": phase.end_time - phase.start_time,
            "percentage": (phase.end_time - phase.start_time) / total_duration * 100
        })
    
    return timeline


def generate_report(
    metrics: SwingMetrics,
    score: SwingScore,
    feedback: SwingFeedback,
    phases: List = None,
    player_name: Optional[str] = None,
    report_id: Optional[str] = None
) -> SwingReport:
    """
    Generate complete swing analysis report.
    
    Args:
        metrics: Extracted swing metrics
        score: Swing scoring result
        feedback: Generated feedback
        phases: Phase segmentation (optional)
        player_name: Player name (optional)
        report_id: Custom report ID (optional)
        
    Returns:
        SwingReport with all analysis data
    """
    if report_id is None:
        report_id = f"swing_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Convert metrics to dict (exclude frame_metrics for size)
    metrics_dict = {
        "x_factor_at_address": metrics.x_factor_at_address,
        "x_factor_at_top": metrics.x_factor_at_top,
        "x_factor_stretch": metrics.x_factor_stretch,
        "shoulder_rotation_at_top": metrics.shoulder_rotation_at_top,
        "hip_rotation_at_top": metrics.hip_rotation_at_top,
        "peak_hip_velocity_pre_impact": metrics.peak_hip_velocity_pre_impact,
        "hip_velocity_at_impact": metrics.hip_velocity_at_impact,
        "peak_shoulder_velocity_post_impact": metrics.peak_shoulder_velocity_post_impact,
        "spine_tilt_at_address": metrics.spine_tilt_at_address,
        "spine_tilt_at_impact": metrics.spine_tilt_at_impact,
        "knee_flex_at_address": metrics.knee_flex_at_address,
        "downswing_duration": metrics.downswing_duration,
        "total_swing_duration": metrics.total_swing_duration,
        "kinematic_sequence_correct": metrics.kinematic_sequence_correct,
        "peak_velocity_order": metrics.peak_velocity_order,
    }
    
    # Convert score to dict
    score_dict = {
        "overall_score": score.overall_score,
        "technique_score": score.technique_score,
        "power_score": score.power_score,
        "timing_score": score.timing_score,
        "posture_score": score.posture_score,
        "metric_scores": score.metric_scores,
        "distance_from_pro": score.distance_from_pro,
        "confidence": score.confidence,
        "strengths": score.strengths,
        "weaknesses": score.weaknesses,
    }
    
    # Convert feedback to dict
    feedback_dict = {
        "summary": feedback.summary,
        "overall_assessment": feedback.overall_assessment,
        "improvement_priority": feedback.improvement_priority,
        "items": [
            {
                "category": item.category,
                "priority": item.priority,
                "issue": item.issue,
                "recommendation": item.recommendation,
                "drill": item.drill,
            }
            for item in feedback.items
        ]
    }
    
    # Generate visualization data
    radar_data = generate_radar_chart_data(score)
    
    phase_timeline = []
    if phases and metrics.total_swing_duration:
        phase_timeline = generate_phase_timeline(phases, metrics.total_swing_duration)
    
    return SwingReport(
        report_id=report_id,
        generated_at=datetime.now().isoformat(),
        player_name=player_name,
        metrics=metrics_dict,
        score=score_dict,
        feedback=feedback_dict,
        radar_chart_data=radar_data,
        phase_timeline=phase_timeline
    )


def report_to_json(report: SwingReport) -> str:
    """Convert report to JSON string."""
    return json.dumps(asdict(report), indent=2)


def report_to_html(report: SwingReport) -> str:
    """Generate HTML report."""
    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Golf Swing Analysis - {report.report_id}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; 
               max-width: 800px; margin: 0 auto; padding: 20px; background: #f5f5f5; }}
        .card {{ background: white; border-radius: 12px; padding: 20px; margin: 20px 0; 
                 box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        .score-big {{ font-size: 48px; font-weight: bold; color: #2ecc71; text-align: center; }}
        .score-label {{ text-align: center; color: #666; }}
        .metric {{ display: flex; justify-content: space-between; padding: 8px 0; 
                   border-bottom: 1px solid #eee; }}
        .metric-name {{ color: #333; }}
        .metric-value {{ font-weight: bold; color: #3498db; }}
        .feedback-item {{ padding: 12px; margin: 8px 0; border-radius: 8px; }}
        .priority-1 {{ background: #fee; border-left: 4px solid #e74c3c; }}
        .priority-2 {{ background: #ffd; border-left: 4px solid #f39c12; }}
        .priority-3 {{ background: #efe; border-left: 4px solid #27ae60; }}
        h1, h2 {{ color: #2c3e50; }}
        .drill {{ background: #f0f0f0; padding: 8px; border-radius: 4px; margin-top: 8px; 
                  font-size: 0.9em; }}
    </style>
</head>
<body>
    <h1>🏌️ Golf Swing Analysis Report</h1>
    <p>Generated: {report.generated_at}</p>
    {f'<p>Player: {report.player_name}</p>' if report.player_name else ''}
    
    <div class="card">
        <div class="score-big">{report.score['overall_score']:.0f}</div>
        <div class="score-label">Overall Score (out of 100)</div>
    </div>
    
    <div class="card">
        <h2>📊 Score Breakdown</h2>
        <div class="metric">
            <span class="metric-name">Technique</span>
            <span class="metric-value">{report.score['technique_score']:.0f}</span>
        </div>
        <div class="metric">
            <span class="metric-name">Power</span>
            <span class="metric-value">{report.score['power_score']:.0f}</span>
        </div>
        <div class="metric">
            <span class="metric-name">Timing</span>
            <span class="metric-value">{report.score['timing_score']:.0f}</span>
        </div>
        <div class="metric">
            <span class="metric-name">Posture</span>
            <span class="metric-value">{report.score['posture_score']:.0f}</span>
        </div>
    </div>
    
    <div class="card">
        <h2>📏 Key Metrics</h2>
        {''.join(f'''<div class="metric">
            <span class="metric-name">{k.replace('_', ' ').title()}</span>
            <span class="metric-value">{v if v is not None else 'N/A'}</span>
        </div>''' for k, v in report.metrics.items() if v is not None and k != 'peak_velocity_order')}
    </div>
    
    <div class="card">
        <h2>💡 Feedback</h2>
        <p><strong>{report.feedback['summary']}</strong></p>
        <p>{report.feedback['overall_assessment']}</p>
        
        {''.join(f'''<div class="feedback-item priority-{item['priority']}">
            <strong>[{item['category'].upper()}]</strong> {item['issue']}<br>
            → {item['recommendation']}
            {f'<div class="drill">💪 Drill: {item["drill"]}</div>' if item.get('drill') else ''}
        </div>''' for item in report.feedback['items'])}
    </div>
    
    <div class="card">
        <h2>✅ Strengths</h2>
        <ul>
            {''.join(f'<li>{s}</li>' for s in report.score['strengths']) or '<li>Keep practicing!</li>'}
        </ul>
        
        <h2>⚠️ Areas to Improve</h2>
        <ul>
            {''.join(f'<li>{w}</li>' for w in report.score['weaknesses']) or '<li>Looking good!</li>'}
        </ul>
    </div>
</body>
</html>"""
    return html


def report_to_svg_card(report: SwingReport, width: int = 800, height: int = 1200) -> str:
    """
    Generate SVG report card (similar to yuqiuren.com style).
    """
    # Radar chart points
    scores = report.radar_chart_data['values']
    center_x, center_y = 400, 300
    radius = 120
    
    # Calculate radar points
    import math
    radar_points = []
    for i, score in enumerate(scores):
        angle = math.radians(90 - i * 90)  # Start from top, go clockwise
        r = radius * (score / 100)
        x = center_x + r * math.cos(angle)
        y = center_y - r * math.sin(angle)
        radar_points.append(f"{x},{y}")
    
    radar_polygon = " ".join(radar_points)
    
    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">
    <defs>
        <linearGradient id="bgGradient" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" style="stop-color:#667eea"/>
            <stop offset="100%" style="stop-color:#764ba2"/>
        </linearGradient>
    </defs>
    
    <!-- Background -->
    <rect width="100%" height="100%" fill="url(#bgGradient)"/>
    
    <!-- Title -->
    <text x="400" y="60" text-anchor="middle" fill="white" font-size="32" font-weight="bold">
        🏌️ Golf Swing Analysis
    </text>
    
    <!-- Score Card -->
    <rect x="50" y="100" width="700" height="180" rx="20" fill="white" opacity="0.95"/>
    <text x="400" y="160" text-anchor="middle" fill="#333" font-size="72" font-weight="bold">
        {report.score['overall_score']:.0f}
    </text>
    <text x="400" y="200" text-anchor="middle" fill="#666" font-size="18">
        Overall Score
    </text>
    <text x="400" y="260" text-anchor="middle" fill="#888" font-size="14">
        Confidence: {report.score['confidence']*100:.0f}%
    </text>
    
    <!-- Radar Chart Background -->
    <rect x="50" y="300" width="700" height="300" rx="20" fill="white" opacity="0.95"/>
    
    <!-- Radar Grid -->
    <circle cx="{center_x}" cy="{center_y}" r="{radius}" fill="none" stroke="#ddd" stroke-width="1"/>
    <circle cx="{center_x}" cy="{center_y}" r="{radius*0.66}" fill="none" stroke="#ddd" stroke-width="1"/>
    <circle cx="{center_x}" cy="{center_y}" r="{radius*0.33}" fill="none" stroke="#ddd" stroke-width="1"/>
    
    <!-- Radar Lines -->
    <line x1="{center_x}" y1="{center_y-radius}" x2="{center_x}" y2="{center_y+radius}" stroke="#ddd"/>
    <line x1="{center_x-radius}" y1="{center_y}" x2="{center_x+radius}" y2="{center_y}" stroke="#ddd"/>
    
    <!-- Radar Polygon -->
    <polygon points="{radar_polygon}" fill="rgba(102, 126, 234, 0.5)" stroke="#667eea" stroke-width="2"/>
    
    <!-- Radar Labels -->
    <text x="{center_x}" y="{center_y-radius-15}" text-anchor="middle" fill="#333" font-size="14">
        Technique ({scores[0]:.0f})
    </text>
    <text x="{center_x+radius+15}" y="{center_y+5}" text-anchor="start" fill="#333" font-size="14">
        Power ({scores[1]:.0f})
    </text>
    <text x="{center_x}" y="{center_y+radius+25}" text-anchor="middle" fill="#333" font-size="14">
        Timing ({scores[2]:.0f})
    </text>
    <text x="{center_x-radius-15}" y="{center_y+5}" text-anchor="end" fill="#333" font-size="14">
        Posture ({scores[3]:.0f})
    </text>
    
    <!-- Feedback -->
    <rect x="50" y="620" width="700" height="530" rx="20" fill="white" opacity="0.95"/>
    <text x="80" y="660" fill="#333" font-size="20" font-weight="bold">Feedback</text>
    <text x="80" y="700" fill="#666" font-size="14">{report.feedback['summary'][:80]}</text>
    
    <!-- Strengths -->
    <text x="80" y="750" fill="#27ae60" font-size="16" font-weight="bold">✅ Strengths</text>
    {''.join(f'<text x="100" y="{780+i*25}" fill="#333" font-size="13">• {s[:60]}</text>' for i, s in enumerate(report.score['strengths'][:3]))}
    
    <!-- Weaknesses -->
    <text x="80" y="880" fill="#e74c3c" font-size="16" font-weight="bold">⚠️ Areas to Improve</text>
    {''.join(f'<text x="100" y="{910+i*25}" fill="#333" font-size="13">• {w[:60]}</text>' for i, w in enumerate(report.score['weaknesses'][:3]))}
    
    <!-- Footer -->
    <text x="400" y="1170" text-anchor="middle" fill="white" font-size="12">
        Generated: {report.generated_at[:10]}
    </text>
</svg>'''
    
    return svg
