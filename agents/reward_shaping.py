"""
SYNAPSCAPE Reward Shaping Agent
Tagline: "Mapping the Neural Road"

This module implements a comprehensive reward shaping system for autonomous driving
with dense rewards, sparse penalties, fining system, goal-based rewards, and
curriculum learning stages.

Author: SYNAPSCAPE Team
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum, auto
import numpy as np
import torch
import torch.nn as nn


class ViolationType(Enum):
    """Types of driving violations tracked by the fining system."""
    COLLISION = auto()
    RED_LIGHT = auto()
    SPEED_LIMIT = auto()
    WRONG_WAY = auto()
    OFF_ROAD = auto()
    NEAR_MISS = auto()
    PEDESTRIAN_VIOLATION = auto()
    UNSAFE_FOLLOWING = auto()


class CurriculumStage(Enum):
    """Curriculum learning stages for progressive training."""
    STAGE_1_LANE_KEEPING = 1
    STAGE_2_SPEED_FOLLOWING = 2
    STAGE_3_TRAFFIC_LIGHTS = 3
    STAGE_4_PEDESTRIAN_AWARENESS = 4
    STAGE_5_FULL_COMPLEXITY = 5
    STAGE_6_EFFICIENCY_BONUS = 6


@dataclass
class VehicleState:
    """Vehicle state information for reward computation."""
    position: np.ndarray  # [x, y, z]
    velocity: np.ndarray  # [vx, vy, vz]
    acceleration: np.ndarray  # [ax, ay, az]
    heading: float  # radians
    steering_angle: float  # radians
    speed: float  # m/s
    previous_steering: float = 0.0  # radians
    previous_acceleration: float = 0.0  # m/s^2


@dataclass
class RoadFeatures:
    """Road and lane information for reward computation."""
    lane_center_offset: float  # meters from lane center
    lane_width: float  # meters
    road_heading: float  # radians
    speed_limit: float  # m/s
    is_on_road: bool
    is_wrong_way: bool
    distance_to_destination: float  # meters
    progress_along_route: float  # 0.0 to 1.0


@dataclass
class PerceptionData:
    """Perception system outputs for reward computation."""
    traffic_light_state: str  # 'red', 'yellow', 'green', 'none'
    pedestrian_detected: bool
    pedestrian_distance: float  # meters
    vehicle_ahead_distance: float  # meters
    vehicle_ahead_speed: float  # m/s
    obstacles_nearby: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class SafetyStatus:
    """Safety-critical events for sparse reward computation."""
    collision: bool = False
    collision_severity: float = 0.0  # 0.0 to 1.0
    red_light_violation: bool = False
    speed_limit_violation: bool = False
    excess_speed: float = 0.0  # m/s over limit
    wrong_way: bool = False
    off_road: bool = False
    near_miss: bool = False
    pedestrian_violation: bool = False
    unsafe_following: bool = False


@dataclass
class RewardConfig:
    """Configuration for reward shaping parameters."""
    # Dense reward weights
    lane_keeping_weight: float = 1.0
    speed_matching_weight: float = 0.5
    smooth_driving_weight: float = 0.3
    progress_weight: float = 1.0
    comfort_weight: float = 0.2
    
    # Sparse penalties
    collision_penalty: float = -1000.0
    red_light_penalty: float = -500.0
    wrong_way_penalty: float = -200.0
    off_road_penalty: float = -300.0
    near_miss_penalty: float = -50.0
    pedestrian_violation_penalty: float = -400.0
    unsafe_following_penalty: float = -100.0
    
    # Speed limit violation
    speed_violation_base: float = -100.0
    
    # Goal-based rewards
    destination_reward: float = 5000.0
    checkpoint_reward: float = 500.0
    time_bonus_multiplier: float = 10.0
    
    # Fining system
    fine_multiplier_base: float = 1.5
    fine_max_multiplier: float = 5.0
    
    # Curriculum settings
    current_stage: CurriculumStage = CurriculumStage.STAGE_1_LANE_KEEPING
    
    # Thresholds
    max_comfortable_jerk: float = 2.5  # m/s^3
    max_comfortable_steering_rate: float = 0.5  # rad/s
    lane_center_threshold: float = 0.3  # meters
    near_miss_distance: float = 3.0  # meters
    safe_following_distance: float = 2.0  # seconds
    
    # Efficiency bonus
    efficiency_bonus_weight: float = 0.5


class RewardShaping:
    """
    Comprehensive reward shaping system for autonomous driving.
    
    Implements dense rewards, sparse penalties, fining system with escalating
    penalties, goal-based rewards, and curriculum learning stages.
    
    Attributes:
        config: RewardConfig instance with reward parameters
        violation_history: Dictionary tracking violation counts per type
        episode_rewards: List of rewards for the current episode
        reward_components: Breakdown of reward components
    
    Example:
        >>> config = RewardConfig()
        >>> reward_shaper = RewardShaping(config)
        >>> vehicle_state = VehicleState(...)
        >>> road_features = RoadFeatures(...)
        >>> perception = PerceptionData(...)
        >>> safety = SafetyStatus(...)
        >>> reward = reward_shaper.compute_reward(
        ...     vehicle_state, action, perception, safety, dt=0.05
        ... )
    """
    
    def __init__(self, config: Optional[RewardConfig] = None):
        """
        Initialize the RewardShaping agent.
        
        Args:
            config: Configuration object with reward parameters.
                   If None, uses default configuration.
        """
        self.config = config or RewardConfig()
        self.violation_history: Dict[ViolationType, int] = {}
        self.episode_rewards: List[float] = []
        self.reward_components: Dict[str, float] = {}
        self.total_distance_traveled: float = 0.0
        self.previous_position: Optional[np.ndarray] = None
        self.checkpoints_reached: int = 0
        self.episode_start_time: float = 0.0
        self.current_time: float = 0.0
        
        # Stage-specific reward masks
        self._stage_masks = self._initialize_stage_masks()
        
    def _initialize_stage_masks(self) -> Dict[CurriculumStage, Dict[str, float]]:
        """Initialize reward component masks for each curriculum stage."""
        return {
            CurriculumStage.STAGE_1_LANE_KEEPING: {
                'lane_keeping': 1.0,
                'speed_matching': 0.0,
                'smooth_driving': 0.5,
                'progress': 0.5,
                'comfort': 0.5,
                'traffic_lights': 0.0,
                'pedestrian': 0.0,
                'efficiency': 0.0,
            },
            CurriculumStage.STAGE_2_SPEED_FOLLOWING: {
                'lane_keeping': 1.0,
                'speed_matching': 1.0,
                'smooth_driving': 0.5,
                'progress': 0.5,
                'comfort': 0.5,
                'traffic_lights': 0.0,
                'pedestrian': 0.0,
                'efficiency': 0.0,
            },
            CurriculumStage.STAGE_3_TRAFFIC_LIGHTS: {
                'lane_keeping': 1.0,
                'speed_matching': 1.0,
                'smooth_driving': 0.8,
                'progress': 0.8,
                'comfort': 0.8,
                'traffic_lights': 1.0,
                'pedestrian': 0.0,
                'efficiency': 0.0,
            },
            CurriculumStage.STAGE_4_PEDESTRIAN_AWARENESS: {
                'lane_keeping': 1.0,
                'speed_matching': 1.0,
                'smooth_driving': 1.0,
                'progress': 1.0,
                'comfort': 1.0,
                'traffic_lights': 1.0,
                'pedestrian': 1.0,
                'efficiency': 0.0,
            },
            CurriculumStage.STAGE_5_FULL_COMPLEXITY: {
                'lane_keeping': 1.0,
                'speed_matching': 1.0,
                'smooth_driving': 1.0,
                'progress': 1.0,
                'comfort': 1.0,
                'traffic_lights': 1.0,
                'pedestrian': 1.0,
                'efficiency': 0.0,
            },
            CurriculumStage.STAGE_6_EFFICIENCY_BONUS: {
                'lane_keeping': 1.0,
                'speed_matching': 1.0,
                'smooth_driving': 1.0,
                'progress': 1.0,
                'comfort': 1.0,
                'traffic_lights': 1.0,
                'pedestrian': 1.0,
                'efficiency': 1.0,
            },
        }
    
    def reset_episode(self) -> None:
        """
        Reset the reward shaper for a new episode.
        
        Clears violation history, episode rewards, and resets tracking variables.
        """
        self.violation_history.clear()
        self.episode_rewards.clear()
        self.reward_components.clear()
        self.total_distance_traveled = 0.0
        self.previous_position = None
        self.checkpoints_reached = 0
        self.episode_start_time = 0.0
        self.current_time = 0.0
    
    def compute_reward(
        self,
        vehicle_state: VehicleState,
        action: np.ndarray,
        perception: PerceptionData,
        safety_status: SafetyStatus,
        dt: float
    ) -> float:
        """
        Compute the total reward for the current step.
        
        Combines dense rewards, sparse penalties, and applies curriculum masking.
        
        Args:
            vehicle_state: Current vehicle state
            action: Action taken [steering, throttle/brake]
            perception: Perception system outputs
            safety_status: Safety-critical event flags
            dt: Time step duration in seconds
        
        Returns:
            Total reward value for the current step
        """
        self.current_time += dt
        
        # Create road features from vehicle state and perception
        road_features = self._extract_road_features(vehicle_state, perception)
        
        # Compute dense rewards
        dense_reward = self.compute_dense_rewards(vehicle_state, road_features, action, dt)
        
        # Compute sparse rewards/penalties
        sparse_reward = self.compute_sparse_rewards(safety_status, perception)
        
        # Compute goal-based rewards
        goal_reward = self._compute_goal_rewards(vehicle_state, road_features)
        
        # Apply curriculum masking
        stage_mask = self._stage_masks[self.config.current_stage]
        masked_dense = self._apply_stage_mask(dense_reward, stage_mask)
        
        # Total reward
        total_reward = masked_dense + sparse_reward + goal_reward
        
        # Store reward components for analysis
        self.reward_components = {
            'dense': masked_dense,
            'sparse': sparse_reward,
            'goal': goal_reward,
            'total': total_reward,
            'lane_keeping': dense_reward.get('lane_keeping', 0.0),
            'speed_matching': dense_reward.get('speed_matching', 0.0),
            'smooth_driving': dense_reward.get('smooth_driving', 0.0),
            'progress': dense_reward.get('progress', 0.0),
            'comfort': dense_reward.get('comfort', 0.0),
            'efficiency': dense_reward.get('efficiency', 0.0),
        }
        
        self.episode_rewards.append(total_reward)
        
        return total_reward
    
    def _extract_road_features(
        self,
        vehicle_state: VehicleState,
        perception: PerceptionData
    ) -> RoadFeatures:
        """
        Extract road features from vehicle state and perception.
        
        This is a placeholder - in practice, this would interface with
        map data or perception outputs.
        
        Args:
            vehicle_state: Current vehicle state
            perception: Perception system outputs
        
        Returns:
            RoadFeatures dataclass
        """
        # Placeholder implementation
        return RoadFeatures(
            lane_center_offset=0.0,
            lane_width=3.5,
            road_heading=vehicle_state.heading,
            speed_limit=13.89,  # 50 km/h in m/s
            is_on_road=True,
            is_wrong_way=False,
            distance_to_destination=100.0,
            progress_along_route=0.5,
        )
    
    def compute_dense_rewards(
        self,
        vehicle_state: VehicleState,
        road_features: RoadFeatures,
        action: np.ndarray,
        dt: float
    ) -> Dict[str, float]:
        """
        Compute dense (continuous) reward components.
        
        Args:
            vehicle_state: Current vehicle state
            road_features: Road and lane information
            action: Action taken [steering, throttle/brake]
            dt: Time step duration in seconds
        
        Returns:
            Dictionary of dense reward components
        """
        rewards = {}
        
        # 1. Lane keeping reward
        lane_offset = abs(road_features.lane_center_offset)
        lane_width = road_features.lane_width
        
        if lane_offset < self.config.lane_center_threshold:
            # Perfect centering
            rewards['lane_keeping'] = 0.1 * self.config.lane_keeping_weight
        else:
            # Decaying reward based on distance from center
            normalized_offset = lane_offset / (lane_width / 2)
            rewards['lane_keeping'] = 0.1 * self.config.lane_keeping_weight * \
                                      max(0.0, 1.0 - normalized_offset)
        
        # 2. Speed matching reward
        target_speed = road_features.speed_limit
        current_speed = vehicle_state.speed
        speed_diff = abs(current_speed - target_speed)
        
        if current_speed <= target_speed:
            # Reward for maintaining proper speed
            rewards['speed_matching'] = self.config.speed_matching_weight * \
                                        (1.0 - speed_diff / target_speed)
        else:
            # Penalty for speeding (but less severe than violation)
            rewards['speed_matching'] = -0.5 * self.config.speed_matching_weight * \
                                        (speed_diff / target_speed)
        
        # 3. Smooth driving reward (jerk penalty)
        if dt > 0:
            jerk = np.linalg.norm(
                vehicle_state.acceleration - 
                np.array([vehicle_state.previous_acceleration, 0, 0])
            ) / dt
            jerk_penalty = min(1.0, jerk / self.config.max_comfortable_jerk)
            rewards['smooth_driving'] = -jerk_penalty * self.config.smooth_driving_weight
        else:
            rewards['smooth_driving'] = 0.0
        
        # 4. Progress reward
        if self.previous_position is not None:
            displacement = vehicle_state.position - self.previous_position
            # Project onto road heading to get forward progress
            forward_vector = np.array([
                math.cos(road_features.road_heading),
                math.sin(road_features.road_heading),
                0.0
            ])
            forward_progress = np.dot(displacement[:2], forward_vector[:2])
            
            if forward_progress > 0 and not road_features.is_wrong_way:
                rewards['progress'] = forward_progress * self.config.progress_weight
                self.total_distance_traveled += forward_progress
            else:
                rewards['progress'] = 0.0
        else:
            rewards['progress'] = 0.0
        
        self.previous_position = vehicle_state.position.copy()
        
        # 5. Comfort reward (steering smoothness)
        if dt > 0:
            steering_rate = abs(action[0] - vehicle_state.previous_steering) / dt
            steering_penalty = min(1.0, steering_rate / self.config.max_comfortable_steering_rate)
            rewards['comfort'] = -steering_penalty * self.config.comfort_weight
        else:
            rewards['comfort'] = 0.0
        
        # 6. Efficiency bonus (stage 6)
        if self.config.current_stage == CurriculumStage.STAGE_6_EFFICIENCY_BONUS:
            # Reward for maintaining good speed while being safe
            efficiency = min(1.0, current_speed / target_speed) * \
                        (1.0 if not perception.vehicle_ahead_distance < 20 else 0.5)
            rewards['efficiency'] = efficiency * self.config.efficiency_bonus_weight
        else:
            rewards['efficiency'] = 0.0
        
        return rewards
    
    def compute_sparse_rewards(
        self,
        safety_status: SafetyStatus,
        perception: PerceptionData
    ) -> float:
        """
        Compute sparse reward components (penalties for violations).
        
        Args:
            safety_status: Safety-critical event flags
            perception: Perception system outputs
        
        Returns:
            Total sparse reward (typically negative)
        """
        total_sparse = 0.0
        
        # Collision penalty
        if safety_status.collision:
            penalty = self.apply_fining_system(
                ViolationType.COLLISION,
                self.config.collision_penalty
            )
            total_sparse += penalty * (1.0 + safety_status.collision_severity)
        
        # Red light violation
        if safety_status.red_light_violation:
            penalty = self.apply_fining_system(
                ViolationType.RED_LIGHT,
                self.config.red_light_penalty
            )
            total_sparse += penalty
        
        # Speed limit violation
        if safety_status.speed_limit_violation:
            base_penalty = self.config.speed_violation_base * \
                          (safety_status.excess_speed / perception.speed_limit 
                           if hasattr(perception, 'speed_limit') and perception.speed_limit > 0 
                           else 1.0)
            penalty = self.apply_fining_system(
                ViolationType.SPEED_LIMIT,
                base_penalty
            )
            total_sparse += penalty
        
        # Wrong way
        if safety_status.wrong_way:
            penalty = self.apply_fining_system(
                ViolationType.WRONG_WAY,
                self.config.wrong_way_penalty
            )
            total_sparse += penalty
        
        # Off road
        if safety_status.off_road:
            penalty = self.apply_fining_system(
                ViolationType.OFF_ROAD,
                self.config.off_road_penalty
            )
            total_sparse += penalty
        
        # Near miss
        if safety_status.near_miss:
            penalty = self.apply_fining_system(
                ViolationType.NEAR_MISS,
                self.config.near_miss_penalty
            )
            total_sparse += penalty
        
        # Pedestrian violation
        if safety_status.pedestrian_violation:
            penalty = self.apply_fining_system(
                ViolationType.PEDESTRIAN_VIOLATION,
                self.config.pedestrian_violation_penalty
            )
            total_sparse += penalty
        
        # Unsafe following
        if safety_status.unsafe_following:
            penalty = self.apply_fining_system(
                ViolationType.UNSAFE_FOLLOWING,
                self.config.unsafe_following_penalty
            )
            total_sparse += penalty
        
        return total_sparse
    
    def apply_fining_system(self, violation_type: ViolationType, base_penalty: float) -> float:
        """
        Apply escalating penalties for repeat violations.
        
        First violation: base penalty
        Repeat violations: penalty * (1.5 ^ count), capped at 5x
        
        Args:
            violation_type: Type of violation
            base_penalty: Base penalty amount (negative)
        
        Returns:
            Escalated penalty amount
        """
        # Get current violation count
        count = self.violation_history.get(violation_type, 0)
        
        # Increment violation count
        self.violation_history[violation_type] = count + 1
        
        # Calculate multiplier
        multiplier = min(
            self.config.fine_max_multiplier,
            self.config.fine_multiplier_base ** count
        )
        
        return base_penalty * multiplier
    
    def _compute_goal_rewards(
        self,
        vehicle_state: VehicleState,
        road_features: RoadFeatures
    ) -> float:
        """
        Compute goal-based rewards.
        
        Args:
            vehicle_state: Current vehicle state
            road_features: Road and lane information
        
        Returns:
            Total goal-based reward
        """
        total_goal = 0.0
        
        # Checkpoint reached
        progress = road_features.progress_along_route
        expected_checkpoints = int(progress * 10)  # 10 checkpoints total
        
        if expected_checkpoints > self.checkpoints_reached:
            new_checkpoints = expected_checkpoints - self.checkpoints_reached
            total_goal += new_checkpoints * self.config.checkpoint_reward
            self.checkpoints_reached = expected_checkpoints
        
        # Destination reached
        if road_features.distance_to_destination < 5.0:  # Within 5 meters
            total_goal += self.config.destination_reward
            
            # Time bonus
            time_bonus = max(0.0, self.episode_start_time - self.current_time)
            total_goal += time_bonus * self.config.time_bonus_multiplier
        
        return total_goal
    
    def _apply_stage_mask(
        self,
        rewards: Dict[str, float],
        mask: Dict[str, float]
    ) -> float:
        """
        Apply curriculum stage mask to reward components.
        
        Args:
            rewards: Dictionary of reward components
            mask: Stage-specific mask values
        
        Returns:
            Masked total reward
        """
        total = 0.0
        
        # Apply masks to each component
        total += rewards.get('lane_keeping', 0.0) * mask.get('lane_keeping', 0.0)
        total += rewards.get('speed_matching', 0.0) * mask.get('speed_matching', 0.0)
        total += rewards.get('smooth_driving', 0.0) * mask.get('smooth_driving', 0.0)
        total += rewards.get('progress', 0.0) * mask.get('progress', 0.0)
        total += rewards.get('comfort', 0.0) * mask.get('comfort', 0.0)
        total += rewards.get('efficiency', 0.0) * mask.get('efficiency', 0.0)
        
        return total
    
    def get_reward_breakdown(self) -> Dict[str, Any]:
        """
        Get detailed breakdown of reward components.
        
        Returns:
            Dictionary containing:
                - current_components: Current step reward components
                - episode_total: Total reward for the episode
                - episode_mean: Mean reward per step
                - violation_history: Count of each violation type
                - distance_traveled: Total distance traveled
                - checkpoints_reached: Number of checkpoints reached
                - current_stage: Current curriculum stage
        """
        episode_total = sum(self.episode_rewards) if self.episode_rewards else 0.0
        episode_mean = episode_total / len(self.episode_rewards) if self.episode_rewards else 0.0
        
        return {
            'current_components': self.reward_components.copy(),
            'episode_total': episode_total,
            'episode_mean': episode_mean,
            'violation_history': {
                vtype.name: count 
                for vtype, count in self.violation_history.items()
            },
            'distance_traveled': self.total_distance_traveled,
            'checkpoints_reached': self.checkpoints_reached,
            'current_stage': self.config.current_stage.name,
            'steps_completed': len(self.episode_rewards),
        }
    
    def set_curriculum_stage(self, stage: CurriculumStage) -> None:
        """
        Set the current curriculum learning stage.
        
        Args:
            stage: New curriculum stage to use
        """
        self.config.current_stage = stage
    
    def advance_curriculum_stage(self) -> bool:
        """
        Advance to the next curriculum stage if possible.
        
        Returns:
            True if advanced, False if already at final stage
        """
        current = self.config.current_stage
        next_value = current.value + 1
        
        if next_value <= CurriculumStage.STAGE_6_EFFICIENCY_BONUS.value:
            self.config.current_stage = CurriculumStage(next_value)
            return True
        return False
    
    def get_violation_summary(self) -> Dict[str, Any]:
        """
        Get a summary of violations for the current episode.
        
        Returns:
            Dictionary with violation statistics
        """
        total_violations = sum(self.violation_history.values())
        unique_types = len(self.violation_history)
        
        most_common = None
        most_count = 0
        for vtype, count in self.violation_history.items():
            if count > most_count:
                most_count = count
                most_common = vtype.name
        
        return {
            'total_violations': total_violations,
            'unique_violation_types': unique_types,
            'most_common_violation': most_common,
            'most_common_count': most_count,
            'violation_breakdown': {
                vtype.name: count 
                for vtype, count in self.violation_history.items()
            }
        }


class RewardNormalizer:
    """
    Normalizes rewards using running statistics.
    
    Useful for stabilizing training with varying reward scales.
    """
    
    def __init__(self, epsilon: float = 1e-8, clip_range: float = 5.0):
        """
        Initialize reward normalizer.
        
        Args:
            epsilon: Small constant for numerical stability
            clip_range: Range to clip normalized rewards
        """
        self.epsilon = epsilon
        self.clip_range = clip_range
        self.mean = 0.0
        self.var = 1.0
        self.count = 0
    
    def update(self, reward: float) -> None:
        """Update running statistics with new reward."""
        self.count += 1
        delta = reward - self.mean
        self.mean += delta / self.count
        delta2 = reward - self.mean
        self.var = ((self.count - 1) * self.var + delta * delta2) / self.count
    
    def normalize(self, reward: float) -> float:
        """
        Normalize reward using running statistics.
        
        Args:
            reward: Raw reward value
        
        Returns:
            Normalized and clipped reward
        """
        std = math.sqrt(self.var) + self.epsilon
        normalized = (reward - self.mean) / std
        return max(-self.clip_range, min(self.clip_range, normalized))


# Convenience functions for common use cases
def create_default_reward_shaper() -> RewardShaping:
    """Create a RewardShaping instance with default configuration."""
    return RewardShaping(RewardConfig())


def create_curriculum_reward_shaper(stage: int) -> RewardShaping:
    """
    Create a RewardShaping instance at a specific curriculum stage.
    
    Args:
        stage: Curriculum stage number (1-6)
    
    Returns:
        Configured RewardShaping instance
    """
    config = RewardConfig()
    config.current_stage = CurriculumStage(stage)
    return RewardShaping(config)


if __name__ == "__main__":
    # Example usage and testing
    print("SYNAPSCAPE Reward Shaping Agent")
    print("Tagline: 'Mapping the Neural Road'")
    print("=" * 50)
    
    # Create reward shaper
    config = RewardConfig()
    shaper = RewardShaping(config)
    
    # Create sample data
    vehicle_state = VehicleState(
        position=np.array([0.0, 0.0, 0.0]),
        velocity=np.array([10.0, 0.0, 0.0]),
        acceleration=np.array([0.5, 0.0, 0.0]),
        heading=0.0,
        steering_angle=0.1,
        speed=10.0,
    )
    
    action = np.array([0.05, 0.3])  # steering, throttle
    
    perception = PerceptionData(
        traffic_light_state='green',
        pedestrian_detected=False,
        pedestrian_distance=50.0,
        vehicle_ahead_distance=30.0,
        vehicle_ahead_speed=12.0,
    )
    
    safety_status = SafetyStatus(
        collision=False,
        red_light_violation=False,
        speed_limit_violation=False,
    )
    
    # Compute reward
    reward = shaper.compute_reward(
        vehicle_state, action, perception, safety_status, dt=0.05
    )
    
    print(f"\nSample reward computed: {reward:.4f}")
    print(f"\nReward breakdown:")
    breakdown = shaper.get_reward_breakdown()
    for key, value in breakdown['current_components'].items():
        print(f"  {key}: {value:.4f}")
    
    # Test fining system
    print("\n\nTesting Fining System:")
    penalty1 = shaper.apply_fining_system(ViolationType.SPEED_LIMIT, -100.0)
    print(f"First speed violation: {penalty1:.2f}")
    penalty2 = shaper.apply_fining_system(ViolationType.SPEED_LIMIT, -100.0)
    print(f"Second speed violation: {penalty2:.2f}")
    penalty3 = shaper.apply_fining_system(ViolationType.SPEED_LIMIT, -100.0)
    print(f"Third speed violation: {penalty3:.2f}")
    
    # Test curriculum stages
    print("\n\nCurriculum Stages:")
    for stage in CurriculumStage:
        shaper.set_curriculum_stage(stage)
        print(f"  {stage.name}: Stage {stage.value}")
