"""
Stage 5: Swing Scoring Model
"""
import numpy as np
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, field

from .feature_extractor import SwingMetrics


@dataclass
class ProBenchmarks:
    """Professional golfer benchmark values."""
    # X-Factor
    x_factor_at_top_mean: float = 45.0
    x_factor_at_top_std: float = 5.0
    
    # Rotation velocities (deg/s)
    peak_hip_velocity_mean: float = 350.0
    peak_hip_velocity_std: float = 50.0
    
    hip_velocity_at_impact_mean: float = 280.0
    hip_velocity_at_impact_std: float = 40.0
    
    peak_shoulder_velocity_mean: float = 320.0
    peak_shoulder_velocity_std: float = 45.0
    
    # Timing
    downswing_duration_mean: float = 0.30
    downswing_duration_std: float = 0.04
    
    # Posture
    spine_tilt_mean: float = 35.0
    spine_tilt_std: float = 5.0


@dataclass
class SwingScore:
    """Swing scoring result."""
    # Overall score (0-100, pro = 100 ± 10)
    overall_score: float
    
    # Category scores (0-100)
    technique_score: float
    power_score: float
    timing_score: float
    posture_score: float
    
    # Individual metric scores
    metric_scores: Dict[str, float] = field(default_factory=dict)
    
    # Distance from pro benchmark (lower = better)
    distance_from_pro: float = 0.0
    
    # Confidence in score
    confidence: float = 0.0
    
    # Breakdown
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)


def normalize_metric(
    value: float,
    mean: float,
    std: float
) -> float:
    """
    Normalize a metric value using z-score normalization.
    
    Returns value in standard deviations from pro mean.
    """
    return (value - mean) / (std + 1e-6)


def score_from_z(z_score: float, max_z: float = 3.0) -> float:
    """
    Convert z-score to 0-100 score.
    
    z = 0 (pro average) -> score = 100
    z = max_z -> score = 0
    """
    # Clamp z-score
    z_clamped = min(abs(z_score), max_z)
    
    # Linear mapping: z=0 -> 100, z=max_z -> 0
    score = 100 * (1 - z_clamped / max_z)
    
    return max(0.0, min(100.0, score))


def calculate_euclidean_distance(
    metrics: Dict[str, float],
    benchmarks: ProBenchmarks
) -> float:
    """
    Calculate Euclidean distance from pro benchmark vector.
    
    Based on Stanford Swing Performance Index methodology.
    """
    # Define the metric mappings
    metric_benchmark_map = {
        "x_factor_at_top": (benchmarks.x_factor_at_top_mean, benchmarks.x_factor_at_top_std),
        "peak_hip_velocity": (benchmarks.peak_hip_velocity_mean, benchmarks.peak_hip_velocity_std),
        "hip_velocity_at_impact": (benchmarks.hip_velocity_at_impact_mean, benchmarks.hip_velocity_at_impact_std),
        "peak_shoulder_velocity": (benchmarks.peak_shoulder_velocity_mean, benchmarks.peak_shoulder_velocity_std),
        "downswing_duration": (benchmarks.downswing_duration_mean, benchmarks.downswing_duration_std),
    }
    
    distances_squared = []
    
    for metric_name, (mean, std) in metric_benchmark_map.items():
        if metric_name in metrics and metrics[metric_name] is not None:
            z = normalize_metric(metrics[metric_name], mean, std)
            distances_squared.append(z ** 2)
    
    if not distances_squared:
        return float('inf')
    
    return np.sqrt(sum(distances_squared))


def score_swing(
    metrics: SwingMetrics,
    benchmarks: Optional[ProBenchmarks] = None
) -> SwingScore:
    """
    Calculate swing score based on extracted metrics.
    
    Uses distance-from-pro methodology validated in research (AUC 0.97).
    
    Args:
        metrics: Extracted swing metrics
        benchmarks: Pro benchmarks (uses defaults if None)
        
    Returns:
        SwingScore with overall and category scores
    """
    if benchmarks is None:
        benchmarks = ProBenchmarks()
    
    metric_scores = {}
    strengths = []
    weaknesses = []
    
    # --- Technique Score ---
    technique_components = []
    
    # X-factor at top
    if metrics.x_factor_at_top is not None:
        z = normalize_metric(metrics.x_factor_at_top, benchmarks.x_factor_at_top_mean, benchmarks.x_factor_at_top_std)
        score = score_from_z(z)
        metric_scores["x_factor_at_top"] = score
        technique_components.append(score)
        
        if score >= 80:
            strengths.append(f"Good X-factor ({metrics.x_factor_at_top:.1f}°)")
        elif score < 50:
            weaknesses.append(f"Low X-factor ({metrics.x_factor_at_top:.1f}°) - increase hip-shoulder separation")
    
    # Kinematic sequence
    if metrics.kinematic_sequence_correct is not None:
        score = 100 if metrics.kinematic_sequence_correct else 40
        metric_scores["kinematic_sequence"] = score
        technique_components.append(score)
        
        if not metrics.kinematic_sequence_correct:
            weaknesses.append("Incorrect kinematic sequence - lead with hips, not shoulders")
    
    technique_score = np.mean(technique_components) if technique_components else 50.0
    
    # --- Power Score ---
    power_components = []
    
    # Peak hip velocity
    if metrics.peak_hip_velocity_pre_impact is not None:
        z = normalize_metric(
            metrics.peak_hip_velocity_pre_impact,
            benchmarks.peak_hip_velocity_mean,
            benchmarks.peak_hip_velocity_std
        )
        score = score_from_z(z)
        metric_scores["peak_hip_velocity"] = score
        power_components.append(score)
        
        if score >= 80:
            strengths.append(f"Strong hip rotation ({metrics.peak_hip_velocity_pre_impact:.0f}°/s)")
        elif score < 50:
            weaknesses.append(f"Low hip rotation speed ({metrics.peak_hip_velocity_pre_impact:.0f}°/s)")
    
    # Hip velocity at impact
    if metrics.hip_velocity_at_impact is not None:
        z = normalize_metric(
            metrics.hip_velocity_at_impact,
            benchmarks.hip_velocity_at_impact_mean,
            benchmarks.hip_velocity_at_impact_std
        )
        score = score_from_z(z)
        metric_scores["hip_velocity_at_impact"] = score
        power_components.append(score)
    
    # Peak shoulder velocity
    if metrics.peak_shoulder_velocity_post_impact is not None:
        z = normalize_metric(
            metrics.peak_shoulder_velocity_post_impact,
            benchmarks.peak_shoulder_velocity_mean,
            benchmarks.peak_shoulder_velocity_std
        )
        score = score_from_z(z)
        metric_scores["peak_shoulder_velocity"] = score
        power_components.append(score)
    
    power_score = np.mean(power_components) if power_components else 50.0
    
    # --- Timing Score ---
    timing_components = []
    
    # Downswing duration
    if metrics.downswing_duration is not None:
        z = normalize_metric(
            metrics.downswing_duration,
            benchmarks.downswing_duration_mean,
            benchmarks.downswing_duration_std
        )
        score = score_from_z(z)
        metric_scores["downswing_duration"] = score
        timing_components.append(score)
        
        if score >= 80:
            strengths.append(f"Good tempo ({metrics.downswing_duration:.2f}s downswing)")
        elif score < 50:
            if metrics.downswing_duration < benchmarks.downswing_duration_mean:
                weaknesses.append("Rushing the downswing - slow down for better control")
            else:
                weaknesses.append("Slow downswing - work on acceleration")
    
    timing_score = np.mean(timing_components) if timing_components else 50.0
    
    # --- Posture Score ---
    posture_components = []
    
    # Spine tilt
    if metrics.spine_tilt_at_address is not None:
        z = normalize_metric(
            metrics.spine_tilt_at_address,
            benchmarks.spine_tilt_mean,
            benchmarks.spine_tilt_std
        )
        score = score_from_z(z)
        metric_scores["spine_tilt"] = score
        posture_components.append(score)
        
        if score >= 80:
            strengths.append("Good address posture")
        elif score < 50:
            weaknesses.append(f"Adjust spine tilt at address ({metrics.spine_tilt_at_address:.1f}°)")
    
    posture_score = np.mean(posture_components) if posture_components else 50.0
    
    # --- Overall Score ---
    # Weighted average of categories
    weights = {
        "technique": 0.35,
        "power": 0.30,
        "timing": 0.20,
        "posture": 0.15
    }
    
    overall_score = (
        weights["technique"] * technique_score +
        weights["power"] * power_score +
        weights["timing"] * timing_score +
        weights["posture"] * posture_score
    )
    
    # Calculate distance from pro benchmark
    metrics_dict = {
        "x_factor_at_top": metrics.x_factor_at_top,
        "peak_hip_velocity": metrics.peak_hip_velocity_pre_impact,
        "hip_velocity_at_impact": metrics.hip_velocity_at_impact,
        "peak_shoulder_velocity": metrics.peak_shoulder_velocity_post_impact,
        "downswing_duration": metrics.downswing_duration,
    }
    
    distance_from_pro = calculate_euclidean_distance(metrics_dict, benchmarks)
    
    # Calculate confidence based on how many metrics we have
    total_possible = 5
    total_present = sum(1 for v in metrics_dict.values() if v is not None)
    confidence = total_present / total_possible
    
    return SwingScore(
        overall_score=overall_score,
        technique_score=technique_score,
        power_score=power_score,
        timing_score=timing_score,
        posture_score=posture_score,
        metric_scores=metric_scores,
        distance_from_pro=distance_from_pro,
        confidence=confidence,
        strengths=strengths,
        weaknesses=weaknesses
    )


def score_to_handicap_estimate(score: float) -> float:
    """
    Rough estimate of handicap from swing score.
    
    Note: This is a very rough approximation. Actual handicap depends
    on many factors beyond swing mechanics.
    
    score 100 -> handicap ~0 (scratch)
    score 80 -> handicap ~10
    score 60 -> handicap ~20
    score 40 -> handicap ~30+
    """
    # Linear mapping with clipping
    handicap = 30 * (1 - (score - 40) / 60)
    return max(0, min(36, handicap))


def compare_to_pro(
    metrics: SwingMetrics,
    pro_name: str = "average_pro"
) -> Dict[str, float]:
    """
    Compare swing metrics to pro benchmarks.
    
    Returns dict of percentage differences from pro.
    """
    benchmarks = ProBenchmarks()
    
    comparisons = {}
    
    if metrics.x_factor_at_top is not None:
        diff = (metrics.x_factor_at_top - benchmarks.x_factor_at_top_mean) / benchmarks.x_factor_at_top_mean * 100
        comparisons["x_factor"] = diff
    
    if metrics.peak_hip_velocity_pre_impact is not None:
        diff = (metrics.peak_hip_velocity_pre_impact - benchmarks.peak_hip_velocity_mean) / benchmarks.peak_hip_velocity_mean * 100
        comparisons["hip_velocity"] = diff
    
    if metrics.downswing_duration is not None:
        diff = (metrics.downswing_duration - benchmarks.downswing_duration_mean) / benchmarks.downswing_duration_mean * 100
        comparisons["downswing_tempo"] = diff
    
    return comparisons
