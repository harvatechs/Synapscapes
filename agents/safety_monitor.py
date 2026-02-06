"""
SYNAPSCAPE SafetyMonitor Agent
Tagline: "Mapping the Neural Road"

Comprehensive safety analysis module for ADAS (Advanced Driver Assistance Systems).
Provides TTC calculations, collision probability assessment, violation detection,
safety metrics tracking, and emergency response recommendations.

Author: ADAS Engineering Team
Version: 1.0.0
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any, NamedTuple
from dataclasses import dataclass, field
from enum import Enum, auto
from collections import deque
import math
from datetime import datetime


class ViolationType(Enum):
    """Types of safety violations that can be detected."""
    SPEED_LIMIT = auto()
    RED_LIGHT = auto()
    STOP_SIGN = auto()
    UNSAFE_FOLLOWING = auto()
    LANE_DEPARTURE_NO_SIGNAL = auto()
    WRONG_WAY = auto()


class RiskLevel(Enum):
    """Risk levels for safety assessment."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    SAFE = "safe"


@dataclass
class VehicleState:
    """Represents the state of a vehicle."""
    position: np.ndarray  # [x, y] in meters
    velocity: np.ndarray  # [vx, vy] in m/s
    heading: float  # radians, 0 = East
    speed: float  # m/s, magnitude of velocity
    acceleration: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))
    yaw_rate: float = 0.0  # rad/s
    width: float = 2.0  # meters
    length: float = 4.5  # meters
    timestamp: float = field(default_factory=lambda: datetime.now().timestamp())


@dataclass
class Obstacle:
    """Represents an obstacle in the environment."""
    id: str
    position: np.ndarray  # [x, y] in meters
    velocity: np.ndarray  # [vx, vy] in m/s
    heading: float  # radians
    width: float = 2.0
    length: float = 4.5
    classification: str = "unknown"  # vehicle, pedestrian, cyclist, etc.
    confidence: float = 1.0
    position_uncertainty: float = 0.5  # meters (1-sigma)
    velocity_uncertainty: float = 0.3  # m/s (1-sigma)


@dataclass
class TrafficLight:
    """Represents a traffic light."""
    id: str
    position: np.ndarray
    state: str  # "red", "yellow", "green", "unknown"
    distance_to_stop_line: float
    time_to_change: Optional[float] = None  # seconds


@dataclass
class RoadFeatures:
    """Represents road features and regulations."""
    speed_limit: float  # m/s
    lane_width: float = 3.5  # meters
    num_lanes: int = 2
    has_stop_sign: bool = False
    stop_line_position: Optional[np.ndarray] = None
    lane_direction: Optional[np.ndarray] = None  # Normalized direction vector
    is_one_way: bool = False


@dataclass
class Violation:
    """Represents a detected violation."""
    type: ViolationType
    timestamp: float
    severity: float  # 0-100
    description: str
    location: Optional[np.ndarray] = None


@dataclass
class TTCResult:
    """Result of TTC calculation."""
    ttc: float  # seconds, inf if no collision
    collision_point: Optional[np.ndarray] = None
    is_collision: bool = False
    risk_level: RiskLevel = RiskLevel.SAFE


@dataclass
class SafetyRecommendation:
    """Safety recommendation for the driver/system."""
    action: str
    priority: int  # 1 = highest
    description: str
    confidence: float = 1.0


class SafetyMetrics:
    """Tracks safety metrics over time."""
    
    def __init__(self, history_size: int = 1000):
        self.history_size = history_size
        self.min_ttc_history: deque = deque(maxlen=history_size)
        self.violations: List[Violation] = []
        self.near_misses: int = 0
        self.total_distance_m: float = 0.0
        self.start_time: float = datetime.now().timestamp()
        self.last_position: Optional[np.ndarray] = None
        self.violation_counts: Dict[ViolationType, int] = {
            vtype: 0 for vtype in ViolationType
        }
        
    def update_distance(self, position: np.ndarray) -> None:
        """Update total distance driven."""
        if self.last_position is not None:
            distance = np.linalg.norm(position - self.last_position)
            self.total_distance_m += distance
        self.last_position = position.copy()
        
    def add_violation(self, violation: Violation) -> None:
        """Add a violation to the record."""
        self.violations.append(violation)
        self.violation_counts[violation.type] += 1
        
    def add_ttc(self, ttc: float) -> None:
        """Add TTC measurement to history."""
        if ttc < float('inf'):
            self.min_ttc_history.append(ttc)
            if ttc < 1.0:  # Near miss threshold
                self.near_misses += 1
                
    def get_min_ttc(self) -> float:
        """Get minimum TTC recorded."""
        if not self.min_ttc_history:
            return float('inf')
        return min(self.min_ttc_history)
    
    def get_average_ttc(self) -> float:
        """Get average TTC over history."""
        if not self.min_ttc_history:
            return float('inf')
        return np.mean(list(self.min_ttc_history))
    
    def reset(self) -> None:
        """Reset all metrics."""
        self.min_ttc_history.clear()
        self.violations.clear()
        self.near_misses = 0
        self.total_distance_m = 0.0
        self.start_time = datetime.now().timestamp()
        self.last_position = None
        self.violation_counts = {vtype: 0 for vtype in ViolationType}


class SafetyMonitor:
    """
    Comprehensive safety monitoring system for ADAS.
    
    Provides:
    - TTC (Time to Collision) calculations (1D and 2D)
    - Collision probability assessment via Monte Carlo simulation
    - Violation detection (speed, traffic signals, lane departure)
    - Safety metrics tracking and scoring
    - Emergency response recommendations
    
    SYNAPSCAPE: "Mapping the Neural Road"
    """
    
    # TTC Thresholds (seconds)
    TTC_CRITICAL = 2.0
    TTC_WARNING = 3.0
    TTC_SAFE = 5.0
    
    # Safety distances
    MIN_FOLLOWING_DISTANCE_M = 2.0  # Minimum safe following distance
    TIME_GAP_S = 2.0  # Recommended time gap to vehicle ahead
    
    # Monte Carlo parameters
    DEFAULT_MC_SAMPLES = 1000
    COLLISION_PROBABILITY_HORIZON = 5.0  # seconds
    
    # Safety score weights
    WEIGHT_TTC = 0.3
    WEIGHT_VIOLATIONS = 0.3
    WEIGHT_NEAR_MISSES = 0.2
    WEIGHT_DISTANCE = 0.2
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the SafetyMonitor.
        
        Args:
            config: Optional configuration dictionary with custom thresholds
        """
        self.config = config or {}
        self.metrics = SafetyMetrics()
        
        # Current state
        self.ego_state: Optional[VehicleState] = None
        self.obstacles: List[Obstacle] = []
        self.traffic_lights: List[TrafficLight] = []
        self.road_features: Optional[RoadFeatures] = None
        
        # TTC tracking for all obstacles
        self.obstacle_ttc: Dict[str, TTCResult] = {}
        
        # Current violations
        self.current_violations: List[Violation] = []
        
        # Emergency state
        self.emergency_active: bool = False
        self.last_update_time: float = 0.0
        
        # Load custom thresholds if provided
        self._load_config()
        
    def _load_config(self) -> None:
        """Load configuration parameters."""
        self.ttc_critical = self.config.get('ttc_critical', self.TTC_CRITICAL)
        self.ttc_warning = self.config.get('ttc_warning', self.TTC_WARNING)
        self.ttc_safe = self.config.get('ttc_safe', self.TTC_SAFE)
        self.min_following_distance = self.config.get(
            'min_following_distance', self.MIN_FOLLOWING_DISTANCE_M
        )
        self.time_gap = self.config.get('time_gap', self.TIME_GAP_S)
        self.mc_samples = self.config.get('mc_samples', self.DEFAULT_MC_SAMPLES)
        
    def update(
        self,
        ego_state: VehicleState,
        obstacles: List[Obstacle],
        traffic_lights: List[TrafficLight],
        road_features: RoadFeatures
    ) -> Dict[str, Any]:
        """
        Update safety status with new perception data.
        
        Args:
            ego_state: Current state of ego vehicle
            obstacles: List of detected obstacles
            traffic_lights: List of traffic lights
            road_features: Road features and regulations
            
        Returns:
            Dictionary containing safety status summary
        """
        self.ego_state = ego_state
        self.obstacles = obstacles
        self.traffic_lights = traffic_lights
        self.road_features = road_features
        self.last_update_time = datetime.now().timestamp()
        
        # Update distance tracking
        self.metrics.update_distance(ego_state.position)
        
        # Calculate TTC for all obstacles
        self._update_all_ttc()
        
        # Check for violations
        self.current_violations = self.check_violations()
        for violation in self.current_violations:
            self.metrics.add_violation(violation)
        
        # Update minimum TTC
        min_ttc = self.get_min_ttc()
        self.metrics.add_ttc(min_ttc)
        
        # Determine emergency state
        self.emergency_active = min_ttc < self.ttc_critical
        
        return self._get_status_summary()
    
    def _update_all_ttc(self) -> None:
        """Calculate TTC for all obstacles."""
        self.obstacle_ttc.clear()
        
        if self.ego_state is None:
            return
            
        for obstacle in self.obstacles:
            ttc_result = self.compute_ttc_2d(
                self.ego_state.position,
                self.ego_state.velocity,
                obstacle.position,
                obstacle.velocity,
                max(self.ego_state.width, self.ego_state.length) / 2,
                max(obstacle.width, obstacle.length) / 2
            )
            self.obstacle_ttc[obstacle.id] = ttc_result
    
    def _get_status_summary(self) -> Dict[str, Any]:
        """Generate safety status summary."""
        min_ttc = self.get_min_ttc()
        safety_score = self.get_safety_score()
        recommendations = self.get_recommendations()
        
        return {
            'timestamp': self.last_update_time,
            'safety_score': safety_score,
            'min_ttc': min_ttc,
            'emergency_active': self.emergency_active,
            'num_violations': len(self.current_violations),
            'num_obstacles': len(self.obstacles),
            'recommendations': [r.action for r in recommendations],
            'risk_level': self._get_overall_risk_level().value
        }
    
    def compute_ttc_1d(self, distance: float, rel_velocity: float) -> float:
        """
        Compute 1D Time to Collision.
        
        TTC = distance / relative_velocity (for same direction)
        
        Args:
            distance: Distance to obstacle (meters)
            rel_velocity: Relative velocity (m/s), positive = closing
            
        Returns:
            TTC in seconds, or inf if no collision
        """
        if rel_velocity <= 0:
            return float('inf')
        
        if distance <= 0:
            return 0.0
            
        ttc = distance / rel_velocity
        return ttc
    
    def compute_ttc_2d(
        self,
        pos1: np.ndarray,
        vel1: np.ndarray,
        pos2: np.ndarray,
        vel2: np.ndarray,
        radius1: float,
        radius2: float
    ) -> TTCResult:
        """
        Compute 2D Time to Collision considering position and velocity vectors.
        
        Solves for collision time between two circles moving with constant velocity.
        Collision occurs when distance between centers <= sum of radii.
        
        Args:
            pos1: Position of object 1 [x, y]
            vel1: Velocity of object 1 [vx, vy]
            pos2: Position of object 2 [x, y]
            vel2: Velocity of object 2 [vx, vy]
            radius1: Radius of object 1
            radius2: Radius of object 2
            
        Returns:
            TTCResult with TTC and collision information
        """
        # Relative position and velocity
        rel_pos = pos1 - pos2
        rel_vel = vel1 - vel2
        
        # Sum of radii (collision threshold)
        collision_dist = radius1 + radius2
        
        # Solve: ||rel_pos + rel_vel * t||^2 = collision_dist^2
        # This is a quadratic: at^2 + bt + c = 0
        a = np.dot(rel_vel, rel_vel)
        b = 2 * np.dot(rel_pos, rel_vel)
        c = np.dot(rel_pos, rel_pos) - collision_dist ** 2
        
        # Check if already colliding
        if c <= 0:
            return TTCResult(
                ttc=0.0,
                collision_point=(pos1 + pos2) / 2,
                is_collision=True,
                risk_level=RiskLevel.CRITICAL
            )
        
        # No relative motion
        if a == 0:
            return TTCResult(ttc=float('inf'), risk_level=RiskLevel.SAFE)
        
        # Discriminant
        discriminant = b ** 2 - 4 * a * c
        
        if discriminant < 0:
            # No real solution - no collision
            return TTCResult(ttc=float('inf'), risk_level=RiskLevel.SAFE)
        
        # Calculate roots
        sqrt_disc = math.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)
        
        # Find smallest positive time
        ttc = float('inf')
        if t1 > 0:
            ttc = t1
        elif t2 > 0:
            ttc = t2
        
        if ttc == float('inf'):
            return TTCResult(ttc=float('inf'), risk_level=RiskLevel.SAFE)
        
        # Calculate collision point
        collision_point = pos1 + vel1 * ttc
        
        # Determine risk level
        risk_level = self._ttc_to_risk_level(ttc)
        
        return TTCResult(
            ttc=ttc,
            collision_point=collision_point,
            is_collision=ttc < self.ttc_safe,
            risk_level=risk_level
        )
    
    def _ttc_to_risk_level(self, ttc: float) -> RiskLevel:
        """Convert TTC to risk level."""
        if ttc <= self.ttc_critical:
            return RiskLevel.CRITICAL
        elif ttc <= self.ttc_warning:
            return RiskLevel.HIGH
        elif ttc <= self.ttc_safe:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW
    
    def get_collision_probability(
        self,
        obstacle: Obstacle,
        samples: int = 1000,
        horizon: float = 5.0
    ) -> float:
        """
        Calculate collision probability using Monte Carlo simulation.
        
        Samples position and velocity uncertainties to estimate
        probability of collision within the time horizon.
        
        Args:
            obstacle: The obstacle to evaluate
            samples: Number of Monte Carlo samples
            horizon: Time horizon for collision prediction (seconds)
            
        Returns:
            Collision probability (0.0 to 1.0)
        """
        if self.ego_state is None:
            return 0.0
        
        # Use configured samples if not specified
        if samples is None:
            samples = self.mc_samples
            
        collision_count = 0
        
        # Vehicle dimensions for collision check
        ego_radius = max(self.ego_state.width, self.ego_state.length) / 2
        obs_radius = max(obstacle.width, obstacle.length) / 2
        collision_threshold = ego_radius + obs_radius
        
        for _ in range(samples):
            # Sample ego position and velocity with uncertainty
            # Assume ego has lower uncertainty
            ego_pos_sample = self.ego_state.position + np.random.normal(0, 0.2, 2)
            ego_vel_sample = self.ego_state.velocity + np.random.normal(0, 0.1, 2)
            
            # Sample obstacle position and velocity with uncertainty
            obs_pos_sample = obstacle.position + np.random.normal(
                0, obstacle.position_uncertainty, 2
            )
            obs_vel_sample = obstacle.velocity + np.random.normal(
                0, obstacle.velocity_uncertainty, 2
            )
            
            # Check for collision at multiple time steps
            for t in np.linspace(0, horizon, 20):
                ego_future = ego_pos_sample + ego_vel_sample * t
                obs_future = obs_pos_sample + obs_vel_sample * t
                
                distance = np.linalg.norm(ego_future - obs_future)
                
                if distance <= collision_threshold:
                    collision_count += 1
                    break
        
        probability = collision_count / samples
        return probability
    
    def check_violations(self) -> List[Violation]:
        """
        Check for all types of safety violations.
        
        Returns:
            List of detected violations
        """
        violations = []
        
        if self.ego_state is None or self.road_features is None:
            return violations
        
        # Speed limit violation
        violation = self._check_speed_limit()
        if violation:
            violations.append(violation)
        
        # Red light violation
        violation = self._check_red_light()
        if violation:
            violations.append(violation)
        
        # Stop sign violation
        violation = self._check_stop_sign()
        if violation:
            violations.append(violation)
        
        # Unsafe following distance
        violation = self._check_following_distance()
        if violation:
            violations.append(violation)
        
        # Lane departure without signal
        violation = self._check_lane_departure()
        if violation:
            violations.append(violation)
        
        # Wrong way driving
        violation = self._check_wrong_way()
        if violation:
            violations.append(violation)
        
        return violations
    
    def _check_speed_limit(self) -> Optional[Violation]:
        """Check for speed limit violation."""
        if self.road_features is None:
            return None
            
        speed_limit = self.road_features.speed_limit
        current_speed = self.ego_state.speed
        
        # Allow 5% margin
        if current_speed > speed_limit * 1.05:
            excess = current_speed - speed_limit
            severity = min(100, (excess / speed_limit) * 100 * 2)
            
            return Violation(
                type=ViolationType.SPEED_LIMIT,
                timestamp=self.last_update_time,
                severity=severity,
                description=f"Speed limit exceeded: {current_speed*3.6:.1f} km/h "
                           f"(limit: {speed_limit*3.6:.1f} km/h)",
                location=self.ego_state.position.copy()
            )
        return None
    
    def _check_red_light(self) -> Optional[Violation]:
        """Check for red light running."""
        for tl in self.traffic_lights:
            if tl.state == "red":
                # Check if we're approaching the intersection too fast
                distance = tl.distance_to_stop_line
                
                if distance < 50 and distance > 0:  # Within 50m
                    # Calculate stopping distance
                    current_speed = self.ego_state.speed
                    # Assume comfortable deceleration of 3 m/s^2
                    stopping_distance = (current_speed ** 2) / (2 * 3.0)
                    
                    if stopping_distance > distance and current_speed > 2.0:
                        severity = min(100, 50 + (current_speed - 5) * 5)
                        
                        return Violation(
                            type=ViolationType.RED_LIGHT,
                            timestamp=self.last_update_time,
                            severity=severity,
                            description=f"Red light violation imminent: "
                                       f"{distance:.1f}m to stop line",
                            location=self.ego_state.position.copy()
                        )
        return None
    
    def _check_stop_sign(self) -> Optional[Violation]:
        """Check for stop sign violation."""
        if not self.road_features.has_stop_sign:
            return None
            
        stop_line = self.road_features.stop_line_position
        if stop_line is None:
            return None
        
        distance = np.linalg.norm(stop_line - self.ego_state.position)
        
        if distance < 10 and distance > 0:
            current_speed = self.ego_state.speed
            
            # Should be stopped or nearly stopped
            if current_speed > 1.0:
                severity = min(100, current_speed * 20)
                
                return Violation(
                    type=ViolationType.STOP_SIGN,
                    timestamp=self.last_update_time,
                    severity=severity,
                    description=f"Stop sign violation: {current_speed*3.6:.1f} km/h "
                               f"at {distance:.1f}m from stop line",
                    location=self.ego_state.position.copy()
                )
        return None
    
    def _check_following_distance(self) -> Optional[Violation]:
        """Check for unsafe following distance."""
        if not self.obstacles:
            return None
        
        # Find closest vehicle ahead
        min_ttc = float('inf')
        closest_obstacle = None
        
        for obstacle in self.obstacles:
            if obstacle.classification == "vehicle":
                # Check if it's ahead (in direction of travel)
                rel_pos = obstacle.position - self.ego_state.position
                heading_vec = np.array([
                    math.cos(self.ego_state.heading),
                    math.sin(self.ego_state.heading)
                ])
                
                # Project onto heading direction
                forward_dist = np.dot(rel_pos, heading_vec)
                
                if forward_dist > 0:  # Ahead of us
                    ttc_result = self.obstacle_ttc.get(obstacle.id)
                    if ttc_result and ttc_result.ttc < min_ttc:
                        min_ttc = ttc_result.ttc
                        closest_obstacle = obstacle
        
        if closest_obstacle and min_ttc < self.time_gap:
            distance = np.linalg.norm(
                closest_obstacle.position - self.ego_state.position
            )
            
            severity = min(100, (self.time_gap - min_ttc) / self.time_gap * 100)
            
            return Violation(
                type=ViolationType.UNSAFE_FOLLOWING,
                timestamp=self.last_update_time,
                severity=severity,
                description=f"Unsafe following: {distance:.1f}m, TTC={min_ttc:.2f}s",
                location=self.ego_state.position.copy()
            )
        return None
    
    def _check_lane_departure(self) -> Optional[Violation]:
        """Check for lane departure without signal."""
        # Simplified check - would need lane boundary data in practice
        # For now, check if we're close to lane edge
        lane_width = self.road_features.lane_width if self.road_features else 3.5
        
        # This would require actual lane detection data
        # Placeholder implementation
        return None
    
    def _check_wrong_way(self) -> Optional[Violation]:
        """Check for wrong way driving."""
        if self.road_features is None:
            return None
            
        lane_direction = self.road_features.lane_direction
        if lane_direction is None:
            return None
        
        # Check if we're driving against the lane direction
        heading_vec = np.array([
            math.cos(self.ego_state.heading),
            math.sin(self.ego_state.heading)
        ])
        
        # Dot product should be positive if going same direction
        alignment = np.dot(heading_vec, lane_direction)
        
        if alignment < -0.7:  # More than ~135 degrees off
            return Violation(
                type=ViolationType.WRONG_WAY,
                timestamp=self.last_update_time,
                severity=100.0,
                description="Wrong way driving detected!",
                location=self.ego_state.position.copy()
            )
        return None
    
    def get_min_ttc(self) -> float:
        """
        Get minimum TTC across all obstacles.
        
        Returns:
            Minimum TTC in seconds, or inf if no obstacles
        """
        if not self.obstacle_ttc:
            return float('inf')
        
        return min(result.ttc for result in self.obstacle_ttc.values())
    
    def get_obstacle_ttc(self, obstacle_id: str) -> Optional[TTCResult]:
        """
        Get TTC result for a specific obstacle.
        
        Args:
            obstacle_id: ID of the obstacle
            
        Returns:
            TTCResult or None if not found
        """
        return self.obstacle_ttc.get(obstacle_id)
    
    def get_safety_score(self) -> float:
        """
        Calculate overall safety score (0-100).
        
        Based on:
        - TTC metrics
        - Violation history
        - Near misses
        - Distance driven without incident
        
        Returns:
            Safety score from 0 (dangerous) to 100 (perfect)
        """
        scores = []
        
        # TTC score
        min_ttc = self.metrics.get_min_ttc()
        if min_ttc == float('inf') or min_ttc > self.ttc_safe:
            ttc_score = 100.0
        elif min_ttc > self.ttc_warning:
            ttc_score = 80.0 + (min_ttc - self.ttc_warning) / \
                       (self.ttc_safe - self.ttc_warning) * 20
        elif min_ttc > self.ttc_critical:
            ttc_score = 50.0 + (min_ttc - self.ttc_critical) / \
                       (self.ttc_warning - self.ttc_critical) * 30
        else:
            ttc_score = max(0, min_ttc / self.ttc_critical * 50)
        scores.append(ttc_score * self.WEIGHT_TTC)
        
        # Violation score
        total_violations = sum(self.metrics.violation_counts.values())
        if total_violations == 0:
            violation_score = 100.0
        else:
            # Penalize more for recent violations
            violation_score = max(0, 100 - total_violations * 10)
        scores.append(violation_score * self.WEIGHT_VIOLATIONS)
        
        # Near miss score
        if self.metrics.near_misses == 0:
            near_miss_score = 100.0
        else:
            near_miss_score = max(0, 100 - self.metrics.near_misses * 15)
        scores.append(near_miss_score * self.WEIGHT_NEAR_MISSES)
        
        # Distance score (reward for distance without incident)
        distance_km = self.metrics.total_distance_m / 1000
        if distance_km < 1:
            distance_score = 100.0
        else:
            distance_score = min(100, 80 + distance_km * 2)
        scores.append(distance_score * self.WEIGHT_DISTANCE)
        
        total_score = sum(scores)
        return max(0, min(100, total_score))
    
    def get_recommendations(self) -> List[SafetyRecommendation]:
        """
        Get safety recommendations based on current state.
        
        Returns:
            List of safety recommendations sorted by priority
        """
        recommendations = []
        
        if self.ego_state is None:
            return recommendations
        
        min_ttc = self.get_min_ttc()
        
        # Emergency brake recommendation
        if min_ttc < self.ttc_critical:
            # Find the obstacle with minimum TTC
            critical_obstacle = None
            for obs_id, ttc_result in self.obstacle_ttc.items():
                if ttc_result.ttc == min_ttc:
                    critical_obstacle = obs_id
                    break
            
            # Calculate required deceleration
            required_decel = self.ego_state.speed / max(min_ttc, 0.1)
            
            recommendations.append(SafetyRecommendation(
                action="EMERGENCY_BRAKE",
                priority=1,
                description=f"Emergency braking required! TTC={min_ttc:.2f}s, "
                           f"deceleration needed: {required_decel:.1f} m/s²",
                confidence=0.95
            ))
        
        # Warning brake recommendation
        elif min_ttc < self.ttc_warning:
            recommendations.append(SafetyRecommendation(
                action="BRAKE",
                priority=2,
                description=f"Brake recommended. TTC={min_ttc:.2f}s",
                confidence=0.85
            ))
        
        # Steering evasion for side obstacles
        for obs_id, ttc_result in self.obstacle_ttc.items():
            if ttc_result.ttc < self.ttc_warning:
                # Check if evasion might be better than braking
                obstacle = next((o for o in self.obstacles if o.id == obs_id), None)
                if obstacle:
                    rel_pos = obstacle.position - self.ego_state.position
                    rel_pos_norm = rel_pos / (np.linalg.norm(rel_pos) + 1e-10)
                    heading_vec = np.array([math.cos(self.ego_state.heading),
                                           math.sin(self.ego_state.heading)])
                    # 2D cross product magnitude: x1*y2 - y1*x2
                    lateral_dist = abs(rel_pos_norm[0] * heading_vec[1] -
                                      rel_pos_norm[1] * heading_vec[0])
                    
                    if lateral_dist > 1.5:  # Enough room to evade
                        recommendations.append(SafetyRecommendation(
                            action="STEER_EVADE",
                            priority=3,
                            description=f"Consider steering evasion for obstacle {obs_id}",
                            confidence=0.7
                        ))
                        break
        
        # Speed adjustment for violations
        for violation in self.current_violations:
            if violation.type == ViolationType.SPEED_LIMIT:
                recommendations.append(SafetyRecommendation(
                    action="REDUCE_SPEED",
                    priority=4,
                    description=f"Reduce speed: {violation.description}",
                    confidence=0.9
                ))
            elif violation.type == ViolationType.RED_LIGHT:
                recommendations.append(SafetyRecommendation(
                    action="STOP",
                    priority=1,
                    description="Stop for red light",
                    confidence=0.95
                ))
            elif violation.type == ViolationType.UNSAFE_FOLLOWING:
                recommendations.append(SafetyRecommendation(
                    action="INCREASE_DISTANCE",
                    priority=3,
                    description="Increase following distance",
                    confidence=0.85
                ))
        
        # Horn activation for critical situations
        if min_ttc < 1.5:
            recommendations.append(SafetyRecommendation(
                action="HORN",
                priority=5,
                description="Alert other drivers with horn",
                confidence=0.6
            ))
        
        # Sort by priority
        recommendations.sort(key=lambda r: r.priority)
        
        return recommendations
    
    def get_emergency_actions(self) -> Dict[str, Any]:
        """
        Get emergency actions for critical situations.
        
        Returns:
            Dictionary with emergency action parameters
        """
        actions = {
            'emergency_brake': False,
            'brake_deceleration': 0.0,
            'steer_angle': 0.0,
            'horn': False,
            'hazard_lights': False
        }
        
        min_ttc = self.get_min_ttc()
        
        if min_ttc < self.ttc_critical:
            actions['emergency_brake'] = True
            actions['brake_deceleration'] = min(
                8.0,  # Max deceleration m/s^2
                self.ego_state.speed / max(min_ttc, 0.1)
            )
            actions['hazard_lights'] = True
            
        if min_ttc < 1.0:
            actions['horn'] = True
        
        return actions
    
    def _get_overall_risk_level(self) -> RiskLevel:
        """Determine overall risk level."""
        min_ttc = self.get_min_ttc()
        
        if min_ttc <= self.ttc_critical:
            return RiskLevel.CRITICAL
        elif min_ttc <= self.ttc_warning:
            return RiskLevel.HIGH
        elif self.current_violations:
            max_severity = max(v.severity for v in self.current_violations)
            if max_severity > 70:
                return RiskLevel.HIGH
            elif max_severity > 40:
                return RiskLevel.MEDIUM
            return RiskLevel.LOW
        elif min_ttc <= self.ttc_safe:
            return RiskLevel.MEDIUM
        
        return RiskLevel.SAFE
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive metrics summary.
        
        Returns:
            Dictionary with all safety metrics
        """
        return {
            'min_ttc_ever': self.metrics.get_min_ttc(),
            'average_ttc': self.metrics.get_average_ttc(),
            'near_misses': self.metrics.near_misses,
            'total_violations': sum(self.metrics.violation_counts.values()),
            'violation_breakdown': {
                vtype.name: count 
                for vtype, count in self.metrics.violation_counts.items()
            },
            'total_distance_km': self.metrics.total_distance_m / 1000,
            'driving_time_hours': (
                datetime.now().timestamp() - self.metrics.start_time
            ) / 3600,
            'current_safety_score': self.get_safety_score(),
            'current_risk_level': self._get_overall_risk_level().value
        }
    
    def reset_metrics(self) -> None:
        """Clear all safety statistics."""
        self.metrics.reset()
        self.obstacle_ttc.clear()
        self.current_violations.clear()
        self.emergency_active = False


# Convenience functions for standalone usage
def create_vehicle_state(
    x: float,
    y: float,
    vx: float,
    vy: float,
    heading: Optional[float] = None,
    width: float = 2.0,
    length: float = 4.5
) -> VehicleState:
    """
    Create a VehicleState from components.
    
    Args:
        x: X position (meters)
        y: Y position (meters)
        vx: X velocity (m/s)
        vy: Y velocity (m/s)
        heading: Heading in radians (calculated from velocity if None)
        width: Vehicle width (meters)
        length: Vehicle length (meters)
        
    Returns:
        VehicleState object
    """
    position = np.array([x, y])
    velocity = np.array([vx, vy])
    speed = np.linalg.norm(velocity)
    
    if heading is None:
        heading = math.atan2(vy, vx)
    
    return VehicleState(
        position=position,
        velocity=velocity,
        heading=heading,
        speed=speed,
        width=width,
        length=length
    )


def create_obstacle(
    obs_id: str,
    x: float,
    y: float,
    vx: float,
    vy: float,
    classification: str = "unknown",
    width: float = 2.0,
    length: float = 4.5,
    position_uncertainty: float = 0.5,
    velocity_uncertainty: float = 0.3
) -> Obstacle:
    """
    Create an Obstacle from components.
    
    Args:
        obs_id: Unique obstacle identifier
        x: X position (meters)
        y: Y position (meters)
        vx: X velocity (m/s)
        vy: Y velocity (m/s)
        classification: Type of obstacle
        width: Obstacle width (meters)
        length: Obstacle length (meters)
        position_uncertainty: Position uncertainty (1-sigma, meters)
        velocity_uncertainty: Velocity uncertainty (1-sigma, m/s)
        
    Returns:
        Obstacle object
    """
    position = np.array([x, y])
    velocity = np.array([vx, vy])
    heading = math.atan2(vy, vx)
    
    return Obstacle(
        id=obs_id,
        position=position,
        velocity=velocity,
        heading=heading,
        width=width,
        length=length,
        classification=classification,
        position_uncertainty=position_uncertainty,
        velocity_uncertainty=velocity_uncertainty
    )


# Example usage and testing
if __name__ == "__main__":
    # Create safety monitor
    monitor = SafetyMonitor()
    
    # Create ego vehicle state
    ego = create_vehicle_state(
        x=0, y=0, vx=20, vy=0,  # 72 km/h heading east
        width=2.0, length=4.5
    )
    
    # Create obstacles
    obstacles = [
        create_obstacle(
            "obs1", x=50, y=0, vx=15, vy=0,  # Slower vehicle ahead
            classification="vehicle"
        ),
        create_obstacle(
            "obs2", x=30, y=2, vx=-10, vy=0,  # Oncoming vehicle
            classification="vehicle"
        ),
    ]
    
    # Create traffic lights
    traffic_lights = [
        TrafficLight(
            id="tl1",
            position=np.array([100, 0]),
            state="green",
            distance_to_stop_line=100
        )
    ]
    
    # Create road features
    road = RoadFeatures(
        speed_limit=25.0,  # 90 km/h
        lane_width=3.5,
        num_lanes=2,
        has_stop_sign=False,
        lane_direction=np.array([1, 0])
    )
    
    # Update safety monitor
    status = monitor.update(ego, obstacles, traffic_lights, road)
    
    print("=" * 60)
    print("SYNAPSCAPE SafetyMonitor - 'Mapping the Neural Road'")
    print("=" * 60)
    print("\nSafety Status:")
    for key, value in status.items():
        print(f"  {key}: {value}")
    
    print("\nTTC Calculations:")
    for obs_id, ttc_result in monitor.obstacle_ttc.items():
        print(f"  {obs_id}: TTC={ttc_result.ttc:.2f}s, "
              f"Risk={ttc_result.risk_level.value}")
    
    print("\nCollision Probabilities:")
    for obs in obstacles:
        prob = monitor.get_collision_probability(obs, samples=500)
        print(f"  {obs.id}: {prob*100:.1f}%")
    
    print("\nViolations:")
    for v in monitor.current_violations:
        print(f"  {v.type.name}: {v.description} (severity: {v.severity:.1f})")
    
    print("\nRecommendations:")
    for rec in monitor.get_recommendations():
        print(f"  [{rec.priority}] {rec.action}: {rec.description}")
    
    print("\nMetrics Summary:")
    metrics = monitor.get_metrics_summary()
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\nSafety Score:", monitor.get_safety_score())
    print("=" * 60)
