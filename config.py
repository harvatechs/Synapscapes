"""
SYNAPSCAPE FSD Simulator - Configuration Module
================================================

"Mapping the Neural Road" - Complete autonomous driving simulation platform.

This module contains all configuration constants for the SYNAPSCAPE FSD Simulator,
including display settings, physics constants, vehicle specifications, sensor
configurations, neural network hyperparameters, and UI theming.

Author: SYNAPSCAPE Team
Version: 2.0.0
License: MIT
Python: >=3.11
PyTorch: >=2.0
PyGame: >=2.0
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from enum import Enum, auto
import numpy as np


# =============================================================================
# PROJECT METADATA
# =============================================================================

PROJECT_NAME: str = "SYNAPSCAPE"
PROJECT_TAGLINE: str = "Mapping the Neural Road"
PROJECT_VERSION: str = "2.0.0"
PROJECT_DESCRIPTION: str = (
    "Full Self-Driving Simulator with Neural Perception, "
    "Reinforcement Learning, and Real-time Visualization"
)
PROJECT_AUTHOR: str = "SYNAPSCAPE Team"
PROJECT_LICENSE: str = "MIT"
MIN_PYTHON_VERSION: Tuple[int, int] = (3, 11)
MIN_PYTORCH_VERSION: str = "2.0"
MIN_PYGAME_VERSION: str = "2.0"


# =============================================================================
# DISPLAY SETTINGS
# =============================================================================

class DisplayMode(Enum):
    """Display rendering modes."""
    WINDOWED = auto()
    FULLSCREEN = auto()
    BORDERLESS = auto()


# Screen dimensions
SCREEN_WIDTH: int = 1920
SCREEN_HEIGHT: int = 1080
SCREEN_SIZE: Tuple[int, int] = (SCREEN_WIDTH, SCREEN_HEIGHT)

# Target frame rate
TARGET_FPS: int = 60
TARGET_DT: float = 1.0 / TARGET_FPS  # Target delta time in seconds

# Display settings
DEFAULT_DISPLAY_MODE: DisplayMode = DisplayMode.WINDOWED
ENABLE_VSYNC: bool = True
ENABLE_ANTIALIASING: bool = True
ANTIALIASING_SAMPLES: int = 4

# UI scaling
UI_SCALE: float = 1.0
MIN_UI_SCALE: float = 0.5
MAX_UI_SCALE: float = 2.0

# Font settings
FONT_NAME: str = "Segoe UI"
FONT_SIZE_SMALL: int = 12
FONT_SIZE_NORMAL: int = 14
FONT_SIZE_LARGE: int = 18
FONT_SIZE_TITLE: int = 24


# =============================================================================
# PHYSICS CONSTANTS
# =============================================================================

class PhysicsConstants:
    """Physical constants for simulation."""
    
    # Gravity (m/s²)
    GRAVITY: float = 9.80665
    
    # Air density at sea level, 15°C (kg/m³)
    AIR_DENSITY: float = 1.225
    
    # Standard atmospheric pressure (Pa)
    ATMOSPHERIC_PRESSURE: float = 101325.0
    
    # Temperature (°C) - standard conditions
    TEMPERATURE: float = 15.0
    
    # Tire friction coefficients
    TIRE_FRICTION_DRY: float = 0.9      # Dry asphalt
    TIRE_FRICTION_WET: float = 0.5      # Wet asphalt
    TIRE_FRICTION_SNOW: float = 0.3     # Snow
    TIRE_FRICTION_ICE: float = 0.15     # Ice
    TIRE_FRICTION_GRAVEL: float = 0.6   # Gravel
    
    # Rolling resistance coefficients
    ROLLING_RESISTANCE_COEFF: float = 0.015
    
    # Aerodynamic drag coefficient (typical sedan)
    DRAG_COEFFICIENT: float = 0.3
    
    # Frontal area (m²) - typical sedan
    FRONTAL_AREA: float = 2.2


# =============================================================================
# VEHICLE SPECIFICATIONS
# =============================================================================

@dataclass
class VehicleSpecs:
    """Vehicle physical specifications."""
    
    # Dimensions (meters)
    wheelbase: float = 2.78          # Distance between front and rear axles
    track_width: float = 1.60        # Distance between left and right wheels
    length: float = 4.69             # Overall length
    width: float = 1.85              # Overall width
    height: float = 1.44             # Overall height
    
    # Mass (kg)
    mass: float = 1800.0             # Curb weight
    mass_with_passengers: float = 2200.0  # Maximum loaded weight
    
    # Center of mass (meters from ground)
    cg_height: float = 0.55
    
    # Performance
    max_speed: float = 250.0 / 3.6   # m/s (250 km/h)
    max_acceleration: float = 4.5    # m/s²
    max_deceleration: float = 8.0    # m/s² (emergency braking)
    
    # Steering
    max_steering_angle: float = np.pi / 4  # 45 degrees
    steering_ratio: float = 16.0     # Steering wheel to wheel angle ratio
    
    # Powertrain
    max_motor_power: float = 250000.0  # Watts (250 kW)
    max_motor_torque: float = 450.0    # Nm
    
    # Tires
    tire_radius: float = 0.35        # meters
    tire_width: float = 0.235        # meters
    tire_aspect_ratio: float = 0.45  # 45%
    
    # Sensor mounting positions (relative to vehicle center)
    camera_mount_height: float = 1.2
    lidar_mount_height: float = 1.8
    radar_mount_height: float = 0.8
    imu_mount_height: float = 0.5


# Default vehicle instance
DEFAULT_VEHICLE = VehicleSpecs()


# =============================================================================
# SENSOR CONFIGURATIONS
# =============================================================================

@dataclass
class CameraConfig:
    """Camera sensor configuration."""
    name: str
    fov_horizontal: float           # degrees
    fov_vertical: float             # degrees
    resolution_width: int
    resolution_height: int
    fps: int
    position: Tuple[float, float, float]  # (x, y, z) relative to vehicle center
    orientation: Tuple[float, float, float]  # (pitch, yaw, roll) in degrees
    
    @property
    def resolution(self) -> Tuple[int, int]:
        return (self.resolution_width, self.resolution_height)


@dataclass
class LiDARConfig:
    """LiDAR sensor configuration."""
    num_beams: int = 32
    max_range: float = 100.0         # meters
    min_range: float = 0.5           # meters
    horizontal_fov: float = 360.0    # degrees
    vertical_fov: float = 30.0       # degrees (-15° to +15°)
    rotation_frequency: float = 10.0  # Hz (10 rotations per second)
    points_per_second: int = 600000
    
    @property
    def horizontal_resolution(self) -> float:
        """Angular resolution in horizontal direction."""
        return self.horizontal_fov / (self.points_per_second / self.num_beams / self.rotation_frequency)
    
    @property
    def vertical_resolution(self) -> float:
        """Angular resolution in vertical direction."""
        return self.vertical_fov / self.num_beams


@dataclass
class RadarConfig:
    """Radar sensor configuration."""
    max_range: float = 150.0         # meters
    min_range: float = 0.5           # meters
    range_resolution: float = 0.5    # meters
    velocity_resolution: float = 0.1  # m/s
    azimuth_fov: float = 90.0        # degrees
    elevation_fov: float = 15.0      # degrees
    update_rate: float = 20.0        # Hz
    max_detectable_velocity: float = 150.0  # m/s


@dataclass
class IMUConfig:
    """IMU (Inertial Measurement Unit) configuration."""
    accelerometer_range: float = 16.0  # g
    gyroscope_range: float = 2000.0    # degrees/second
    accelerometer_noise: float = 0.001  # g/sqrt(Hz)
    gyroscope_noise: float = 0.01      # degrees/s/sqrt(Hz)
    update_rate: float = 100.0         # Hz
    temperature_range: Tuple[float, float] = (-40.0, 85.0)  # °C


@dataclass
class GPSConfig:
    """GPS sensor configuration."""
    update_rate: float = 10.0        # Hz
    horizontal_accuracy: float = 1.5  # meters (95% confidence)
    vertical_accuracy: float = 3.0    # meters
    velocity_accuracy: float = 0.1    # m/s


# Camera array configuration (8 cameras for 360° coverage)
CAMERA_CONFIGS: List[CameraConfig] = [
    # Front narrow camera - long range detection
    CameraConfig(
        name="front_narrow",
        fov_horizontal=35.0,
        fov_vertical=20.0,
        resolution_width=1280,
        resolution_height=720,
        fps=30,
        position=(2.0, 0.0, 1.2),
        orientation=(-5.0, 0.0, 0.0)
    ),
    # Front wide camera - short range, wide FOV
    CameraConfig(
        name="front_wide",
        fov_horizontal=120.0,
        fov_vertical=80.0,
        resolution_width=1280,
        resolution_height=720,
        fps=30,
        position=(2.0, 0.0, 1.2),
        orientation=(-10.0, 0.0, 0.0)
    ),
    # Front main camera - primary perception
    CameraConfig(
        name="front_main",
        fov_horizontal=60.0,
        fov_vertical=40.0,
        resolution_width=1920,
        resolution_height=1080,
        fps=60,
        position=(2.0, 0.0, 1.2),
        orientation=(-5.0, 0.0, 0.0)
    ),
    # Left forward camera
    CameraConfig(
        name="left_forward",
        fov_horizontal=80.0,
        fov_vertical=60.0,
        resolution_width=1280,
        resolution_height=720,
        fps=30,
        position=(1.0, -0.9, 1.2),
        orientation=(-5.0, -60.0, 0.0)
    ),
    # Right forward camera
    CameraConfig(
        name="right_forward",
        fov_horizontal=80.0,
        fov_vertical=60.0,
        resolution_width=1280,
        resolution_height=720,
        fps=30,
        position=(1.0, 0.9, 1.2),
        orientation=(-5.0, 60.0, 0.0)
    ),
    # Left rearward camera
    CameraConfig(
        name="left_rearward",
        fov_horizontal=80.0,
        fov_vertical=60.0,
        resolution_width=1280,
        resolution_height=720,
        fps=30,
        position=(-1.0, -0.9, 1.2),
        orientation=(-5.0, -120.0, 0.0)
    ),
    # Right rearward camera
    CameraConfig(
        name="right_rearward",
        fov_horizontal=80.0,
        fov_vertical=60.0,
        resolution_width=1280,
        resolution_height=720,
        fps=30,
        position=(-1.0, 0.9, 1.2),
        orientation=(-5.0, 120.0, 0.0)
    ),
    # Rear camera
    CameraConfig(
        name="rear",
        fov_horizontal=100.0,
        fov_vertical=70.0,
        resolution_width=1280,
        resolution_height=720,
        fps=30,
        position=(-2.0, 0.0, 1.2),
        orientation=(-5.0, 180.0, 0.0)
    ),
]

# Sensor instances
DEFAULT_LIDAR = LiDARConfig()
DEFAULT_RADAR = RadarConfig()
DEFAULT_IMU = IMUConfig()
DEFAULT_GPS = GPSConfig()


# =============================================================================
# NEURAL NETWORK HYPERPARAMETERS
# =============================================================================

@dataclass
class MobileNetV3Config:
    """MobileNetV3 backbone configuration for perception."""
    width_mult: float = 1.0
    dropout: float = 0.2
    num_classes: int = 1000  # ImageNet classes (will be modified for detection)
    
    # Feature pyramid network channels
    fpn_channels: List[int] = field(default_factory=lambda: [24, 40, 112, 160])
    
    # Detection head channels
    detection_channels: int = 256
    
    # Segmentation head channels
    segmentation_channels: int = 128


@dataclass
class LSTMConfig:
    """LSTM temporal modeling configuration."""
    input_size: int = 512
    hidden_size: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = False
    batch_first: bool = True
    
    # Temporal settings
    sequence_length: int = 10  # Number of frames to process
    temporal_stride: int = 1


@dataclass
class PPOConfig:
    """Proximal Policy Optimization hyperparameters."""
    
    # Network architecture
    actor_hidden_sizes: List[int] = field(default_factory=lambda: [512, 256, 128])
    critic_hidden_sizes: List[int] = field(default_factory=lambda: [512, 256, 128])
    
    # Learning rates
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    
    # PPO-specific parameters
    gamma: float = 0.99            # Discount factor
    lambda_gae: float = 0.95       # GAE lambda
    clip_epsilon: float = 0.2      # Clipping parameter
    entropy_coef: float = 0.01     # Entropy bonus coefficient
    value_coef: float = 0.5        # Value loss coefficient
    max_grad_norm: float = 0.5     # Gradient clipping
    
    # Training parameters
    num_epochs: int = 10           # Epochs per update
    batch_size: int = 64
    buffer_size: int = 2048        # Steps before update
    
    # Exploration
    initial_std: float = 1.0
    min_std: float = 0.1
    std_decay: float = 0.995


@dataclass
class TransformerConfig:
    """Transformer configuration for prediction and planning."""
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_seq_length: int = 100


# Neural network instances
DEFAULT_MOBILENET = MobileNetV3Config()
DEFAULT_LSTM = LSTMConfig()
DEFAULT_PPO = PPOConfig()
DEFAULT_TRANSFORMER = TransformerConfig()


# =============================================================================
# REWARD FUNCTION WEIGHTS
# =============================================================================

@dataclass
class RewardWeights:
    """Weights for reward function components."""
    
    # Primary objectives
    lane_keeping: float = 1.0        # Stay in lane
    speed_matching: float = 0.5      # Match target speed
    progress: float = 2.0            # Forward progress
    
    # Safety penalties
    collision: float = -100.0        # Collision penalty
    near_collision: float = -10.0    # Near-miss penalty
    
    # Traffic compliance
    traffic_light_violation: float = -50.0
    stop_sign_violation: float = -30.0
    speed_limit_violation: float = -5.0
    
    # Comfort metrics
    jerk_penalty: float = -0.1       # Jerk (acceleration change)
    lateral_acceleration: float = -0.5  # Lateral G-force
    steering_rate: float = -0.1      # Steering wheel velocity
    
    # Efficiency
    fuel_efficiency: float = 0.1     # Energy efficiency bonus
    time_efficiency: float = 0.5     # Reaching destination quickly
    
    # Smooth driving
    smoothness: float = 0.2          # Smooth acceleration/braking
    
    @property
    def total_primary_weight(self) -> float:
        """Sum of primary objective weights."""
        return self.lane_keeping + self.speed_matching + self.progress


DEFAULT_REWARD_WEIGHTS = RewardWeights()


# =============================================================================
# FINING SYSTEM (PENALTIES)
# =============================================================================

class ViolationType(Enum):
    """Types of traffic violations."""
    SPEEDING = "speeding"
    RED_LIGHT = "red_light"
    STOP_SIGN = "stop_sign"
    LANE_VIOLATION = "lane_violation"
    COLLISION = "collision"
    WRONG_WAY = "wrong_way"
    PEDESTRIAN_VIOLATION = "pedestrian_violation"


@dataclass
class FiningSystem:
    """Escalating penalty system for repeated violations."""
    
    # Base penalty amounts
    base_penalties: Dict[ViolationType, float] = field(default_factory=lambda: {
        ViolationType.SPEEDING: 10.0,
        ViolationType.RED_LIGHT: 50.0,
        ViolationType.STOP_SIGN: 30.0,
        ViolationType.LANE_VIOLATION: 20.0,
        ViolationType.COLLISION: 100.0,
        ViolationType.WRONG_WAY: 40.0,
        ViolationType.PEDESTRIAN_VIOLATION: 80.0,
    })
    
    # Escalation multipliers for repeated violations
    escalation_multipliers: List[float] = field(default_factory=lambda: [
        1.0,   # First violation
        1.5,   # Second violation
        2.0,   # Third violation
        3.0,   # Fourth violation
        5.0,   # Fifth and beyond
    ])
    
    # Violation counter reset time (seconds)
    reset_time: float = 60.0
    
    # Maximum penalty cap
    max_penalty_multiplier: float = 5.0
    
    def get_penalty(self, violation_type: ViolationType, count: int) -> float:
        """
        Calculate penalty for a violation based on occurrence count.
        
        Args:
            violation_type: Type of violation
            count: Number of times this violation has occurred
            
        Returns:
            Penalty amount
        """
        base = self.base_penalties.get(violation_type, 10.0)
        if count < len(self.escalation_multipliers):
            multiplier = self.escalation_multipliers[count]
        else:
            multiplier = self.max_penalty_multiplier
        return base * multiplier


DEFAULT_FINING_SYSTEM = FiningSystem()


# =============================================================================
# CURRICULUM LEARNING STAGES
# =============================================================================

@dataclass
class CurriculumStage:
    """Single curriculum learning stage."""
    name: str
    min_episodes: int
    max_episodes: int
    difficulty_multiplier: float
    description: str
    
    # Environment modifications
    traffic_density: float
    pedestrian_density: float
    weather_severity: float
    time_of_day: str  # "day", "night", "mixed"
    
    # Success criteria
    min_success_rate: float
    min_avg_reward: float


CURRICULUM_STAGES: List[CurriculumStage] = [
    CurriculumStage(
        name="basic_driving",
        min_episodes=0,
        max_episodes=10000,
        difficulty_multiplier=0.3,
        description="Basic lane keeping on empty highway",
        traffic_density=0.1,
        pedestrian_density=0.0,
        weather_severity=0.0,
        time_of_day="day",
        min_success_rate=0.9,
        min_avg_reward=50.0
    ),
    CurriculumStage(
        name="light_traffic",
        min_episodes=10000,
        max_episodes=25000,
        difficulty_multiplier=0.5,
        description="Light traffic with simple scenarios",
        traffic_density=0.3,
        pedestrian_density=0.1,
        weather_severity=0.0,
        time_of_day="day",
        min_success_rate=0.85,
        min_avg_reward=45.0
    ),
    CurriculumStage(
        name="urban_driving",
        min_episodes=25000,
        max_episodes=45000,
        difficulty_multiplier=0.7,
        description="Urban environment with intersections",
        traffic_density=0.5,
        pedestrian_density=0.3,
        weather_severity=0.2,
        time_of_day="mixed",
        min_success_rate=0.8,
        min_avg_reward=40.0
    ),
    CurriculumStage(
        name="complex_scenarios",
        min_episodes=45000,
        max_episodes=65000,
        difficulty_multiplier=0.85,
        description="Complex scenarios with traffic lights",
        traffic_density=0.7,
        pedestrian_density=0.4,
        weather_severity=0.4,
        time_of_day="mixed",
        min_success_rate=0.75,
        min_avg_reward=35.0
    ),
    CurriculumStage(
        name="adverse_conditions",
        min_episodes=65000,
        max_episodes=85000,
        difficulty_multiplier=1.0,
        description="Adverse weather and lighting conditions",
        traffic_density=0.8,
        pedestrian_density=0.5,
        weather_severity=0.7,
        time_of_day="mixed",
        min_success_rate=0.7,
        min_avg_reward=30.0
    ),
    CurriculumStage(
        name="expert_challenges",
        min_episodes=85000,
        max_episodes=100000,
        difficulty_multiplier=1.2,
        description="Expert-level challenging scenarios",
        traffic_density=1.0,
        pedestrian_density=0.6,
        weather_severity=0.9,
        time_of_day="mixed",
        min_success_rate=0.65,
        min_avg_reward=25.0
    ),
]


def get_current_stage(episode: int) -> CurriculumStage:
    """
    Get the current curriculum stage based on episode count.
    
    Args:
        episode: Current episode number
        
    Returns:
        Current curriculum stage
    """
    for stage in CURRICULUM_STAGES:
        if stage.min_episodes <= episode < stage.max_episodes:
            return stage
    return CURRICULUM_STAGES[-1]


# =============================================================================
# ADAS PARAMETERS
# =============================================================================

@dataclass
class TACCConfig:
    """Traffic-Aware Cruise Control parameters."""
    
    # Following distance settings (seconds)
    min_following_time: float = 1.0
    default_following_time: float = 2.0
    max_following_time: float = 4.0
    
    # Distance in meters at different speeds
    min_following_distance: float = 3.0
    comfortable_following_distance: float = 20.0
    
    # Acceleration limits
    max_acceleration: float = 3.0    # m/s²
    max_deceleration: float = 4.0    # m/s²
    comfortable_deceleration: float = 2.0
    
    # Speed limits
    min_set_speed: float = 0.0       # m/s
    max_set_speed: float = 150.0 / 3.6  # m/s (150 km/h)
    
    # Response settings
    reaction_time: float = 0.5       # seconds
    smoothing_factor: float = 0.8


@dataclass
class AEBConfig:
    """Automatic Emergency Braking parameters."""
    
    # Time-to-collision thresholds
    ttc_warning: float = 3.0         # seconds - warning
    ttc_brake: float = 2.0           # seconds - partial braking
    ttc_emergency: float = 1.0       # seconds - emergency braking
    
    # Detection ranges
    pedestrian_detection_range: float = 50.0
    vehicle_detection_range: float = 150.0
    cyclist_detection_range: float = 60.0
    
    # Braking force
    partial_brake_deceleration: float = 4.0   # m/s²
    emergency_brake_deceleration: float = 8.0  # m/s²
    
    # System limits
    min_activation_speed: float = 5.0 / 3.6   # m/s (5 km/h)
    max_activation_speed: float = 200.0 / 3.6  # m/s (200 km/h)
    
    # False positive mitigation
    confirmation_frames: int = 3


@dataclass
class LKAConfig:
    """Lane Keeping Assist parameters."""
    
    # Lane detection
    min_lane_width: float = 2.5      # meters
    max_lane_width: float = 4.5      # meters
    lane_confidence_threshold: float = 0.7
    
    # Position thresholds
    warning_offset: float = 0.3      # meters from lane center
    intervention_offset: float = 0.5  # meters from lane center
    
    # Steering torque limits
    max_torque: float = 3.0          # Nm
    gentle_torque: float = 1.0       # Nm
    
    # Haptic feedback
    haptic_intensity: float = 0.5
    haptic_frequency: float = 25.0   # Hz
    
    # Speed range
    min_speed: float = 15.0 / 3.6    # m/s (15 km/h)
    max_speed: float = 200.0 / 3.6   # m/s (200 km/h)
    
    # Curve handling
    max_lateral_acceleration: float = 3.0  # m/s²


@dataclass
class BlindSpotConfig:
    """Blind Spot Monitoring parameters."""
    detection_range: float = 20.0    # meters
    detection_width: float = 3.5     # meters
    warning_distance: float = 10.0   # meters
    min_speed: float = 10.0 / 3.6    # m/s (10 km/h)


@dataclass
class ParkingAssistConfig:
    """Parking Assist parameters."""
    max_detection_range: float = 5.0  # meters
    min_detection_range: float = 0.3  # meters
    warning_zones: List[float] = field(default_factory=lambda: [1.0, 0.5, 0.3])
    beep_frequency_max: float = 10.0  # Hz


# ADAS instances
DEFAULT_TACC = TACCConfig()
DEFAULT_AEB = AEBConfig()
DEFAULT_LKA = LKAConfig()
DEFAULT_BLIND_SPOT = BlindSpotConfig()
DEFAULT_PARKING_ASSIST = ParkingAssistConfig()


# =============================================================================
# COLOR SCHEMES (Tesla-Style UI)
# =============================================================================

@dataclass
class ColorScheme:
    """Tesla-style UI color scheme."""
    
    # Background colors
    background_dark: Tuple[int, int, int] = (0, 0, 0)
    background_panel: Tuple[int, int, int] = (20, 20, 20)
    background_overlay: Tuple[int, int, int] = (0, 0, 0, 180)  # With alpha
    
    # Primary accent colors
    accent_blue: Tuple[int, int, int] = (0, 150, 255)
    accent_green: Tuple[int, int, int] = (0, 255, 100)
    accent_red: Tuple[int, int, int] = (255, 50, 50)
    accent_orange: Tuple[int, int, int] = (255, 150, 0)
    accent_yellow: Tuple[int, int, int] = (255, 220, 0)
    accent_white: Tuple[int, int, int] = (255, 255, 255)
    accent_gray: Tuple[int, int, int] = (150, 150, 150)
    
    # UI element colors
    lane_color: Tuple[int, int, int] = (0, 150, 255)
    lane_dashed: Tuple[int, int, int] = (100, 100, 100)
    vehicle_ego: Tuple[int, int, int] = (0, 255, 100)
    vehicle_other: Tuple[int, int, int] = (255, 150, 0)
    pedestrian: Tuple[int, int, int] = (255, 50, 50)
    cyclist: Tuple[int, int, int] = (255, 220, 0)
    traffic_light_red: Tuple[int, int, int] = (255, 0, 0)
    traffic_light_yellow: Tuple[int, int, int] = (255, 255, 0)
    traffic_light_green: Tuple[int, int, int] = (0, 255, 0)
    stop_sign: Tuple[int, int, int] = (255, 0, 0)
    
    # HUD colors
    hud_primary: Tuple[int, int, int] = (255, 255, 255)
    hud_secondary: Tuple[int, int, int] = (180, 180, 180)
    hud_warning: Tuple[int, int, int] = (255, 150, 0)
    hud_critical: Tuple[int, int, int] = (255, 50, 50)
    hud_success: Tuple[int, int, int] = (0, 255, 100)
    
    # Text colors
    text_primary: Tuple[int, int, int] = (255, 255, 255)
    text_secondary: Tuple[int, int, int] = (180, 180, 180)
    text_disabled: Tuple[int, int, int] = (100, 100, 100)
    
    # Grid colors
    grid_major: Tuple[int, int, int] = (40, 40, 40)
    grid_minor: Tuple[int, int, int] = (25, 25, 25)
    
    # Visualization colors for sensors
    camera_fov: Tuple[int, int, int, int] = (0, 150, 255, 50)  # With alpha
    lidar_point: Tuple[int, int, int] = (0, 255, 100)
    radar_detection: Tuple[int, int, int] = (255, 150, 0)
    
    def get_with_alpha(self, color: Tuple[int, ...], alpha: int) -> Tuple[int, ...]:
        """Add alpha channel to an RGB color."""
        if len(color) == 3:
            return (*color, alpha)
        return color


# Default color scheme
DEFAULT_COLORS = ColorScheme()

# Alternative dark theme
DARK_COLORS = ColorScheme(
    background_dark=(10, 10, 15),
    background_panel=(25, 25, 35),
    accent_blue=(50, 150, 250),
    accent_green=(50, 220, 100),
)


# =============================================================================
# DEBUG AND LOGGING
# =============================================================================

@dataclass
class DebugConfig:
    """Debug and logging configuration."""
    
    # Logging levels
    log_level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    log_to_file: bool = True
    log_file_path: str = "logs/synapscape.log"
    log_max_size: int = 10 * 1024 * 1024  # 10 MB
    log_backup_count: int = 5
    
    # Debug visualization
    show_fps: bool = True
    show_sensor_ranges: bool = False
    show_debug_info: bool = False
    show_bounding_boxes: bool = False
    show_trajectory: bool = True
    
    # Performance monitoring
    profile_performance: bool = False
    profile_memory: bool = False
    save_performance_data: bool = False
    
    # Simulation debugging
    pause_on_error: bool = False
    slow_motion_factor: float = 1.0  # 1.0 = normal speed
    
    # Inspector console
    inspector_enabled: bool = True
    inspector_width: int = 400
    inspector_position: str = "right"  # "left" or "right"


DEFAULT_DEBUG = DebugConfig()


# =============================================================================
# FILE PATHS
# =============================================================================

class Paths:
    """File system paths for the simulator."""
    
    # Base directories
    ASSETS_DIR: str = "assets"
    MODELS_DIR: str = "models"
    LOGS_DIR: str = "logs"
    DATA_DIR: str = "data"
    CHECKPOINTS_DIR: str = "checkpoints"
    RECORDINGS_DIR: str = "recordings"
    
    # Asset subdirectories
    TEXTURES_DIR: str = f"{ASSETS_DIR}/textures"
    MESHES_DIR: str = f"{ASSETS_DIR}/meshes"
    SOUNDS_DIR: str = f"{ASSETS_DIR}/sounds"
    FONTS_DIR: str = f"{ASSETS_DIR}/fonts"
    MAPS_DIR: str = f"{ASSETS_DIR}/maps"
    
    # Model files
    PERCEPTION_MODEL: str = f"{MODELS_DIR}/perception.pth"
    PREDICTION_MODEL: str = f"{MODELS_DIR}/prediction.pth"
    PLANNING_MODEL: str = f"{MODELS_DIR}/planning.pth"
    CONTROL_MODEL: str = f"{MODELS_DIR}/control.pth"
    
    # Configuration files
    SCENARIOS_FILE: str = f"{DATA_DIR}/scenarios.json"
    MAP_DATA_FILE: str = f"{DATA_DIR}/map_data.json"


# =============================================================================
# MISCELLANEOUS CONSTANTS
# =============================================================================

# Unit conversions
KM_H_TO_M_S: float = 1000.0 / 3600.0  # km/h to m/s
M_S_TO_KM_H: float = 3600.0 / 1000.0  # m/s to km/h
MILES_TO_METERS: float = 1609.34
METERS_TO_MILES: float = 1.0 / 1609.34

# Mathematical constants
DEG_TO_RAD: float = np.pi / 180.0
RAD_TO_DEG: float = 180.0 / np.pi

# Time constants
SECONDS_PER_MINUTE: int = 60
MINUTES_PER_HOUR: int = 60
HOURS_PER_DAY: int = 24

# Default random seed
DEFAULT_RANDOM_SEED: int = 42

# Version info string
VERSION_INFO: str = f"{PROJECT_NAME} v{PROJECT_VERSION} - {PROJECT_TAGLINE}"


# =============================================================================
# CONFIGURATION VALIDATION
# =============================================================================

def validate_config() -> List[str]:
    """
    Validate all configuration settings.
    
    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []
    
    # Validate display settings
    if SCREEN_WIDTH <= 0 or SCREEN_HEIGHT <= 0:
        errors.append("Invalid screen dimensions")
    
    if TARGET_FPS <= 0:
        errors.append("Invalid target FPS")
    
    # Validate vehicle specs
    if DEFAULT_VEHICLE.mass <= 0:
        errors.append("Vehicle mass must be positive")
    
    if DEFAULT_VEHICLE.wheelbase <= 0:
        errors.append("Vehicle wheelbase must be positive")
    
    # Validate sensor configs
    for camera in CAMERA_CONFIGS:
        if camera.resolution_width <= 0 or camera.resolution_height <= 0:
            errors.append(f"Invalid resolution for camera {camera.name}")
    
    if DEFAULT_LIDAR.num_beams <= 0:
        errors.append("LiDAR must have at least one beam")
    
    # Validate PPO config
    if DEFAULT_PPO.gamma <= 0 or DEFAULT_PPO.gamma > 1:
        errors.append("PPO gamma must be in (0, 1]")
    
    if DEFAULT_PPO.clip_epsilon <= 0:
        errors.append("PPO clip epsilon must be positive")
    
    return errors


# Run validation on import
_CONFIG_ERRORS = validate_config()
if _CONFIG_ERRORS:
    import warnings
    for error in _CONFIG_ERRORS:
        warnings.warn(f"Configuration error: {error}")


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    # Project metadata
    "PROJECT_NAME",
    "PROJECT_TAGLINE",
    "PROJECT_VERSION",
    "PROJECT_DESCRIPTION",
    "VERSION_INFO",
    
    # Display
    "DisplayMode",
    "SCREEN_WIDTH",
    "SCREEN_HEIGHT",
    "SCREEN_SIZE",
    "TARGET_FPS",
    "TARGET_DT",
    
    # Physics
    "PhysicsConstants",
    
    # Vehicle
    "VehicleSpecs",
    "DEFAULT_VEHICLE",
    
    # Sensors
    "CameraConfig",
    "LiDARConfig",
    "RadarConfig",
    "IMUConfig",
    "GPSConfig",
    "CAMERA_CONFIGS",
    "DEFAULT_LIDAR",
    "DEFAULT_RADAR",
    "DEFAULT_IMU",
    "DEFAULT_GPS",
    
    # Neural networks
    "MobileNetV3Config",
    "LSTMConfig",
    "PPOConfig",
    "TransformerConfig",
    "DEFAULT_MOBILENET",
    "DEFAULT_LSTM",
    "DEFAULT_PPO",
    "DEFAULT_TRANSFORMER",
    
    # Rewards and penalties
    "RewardWeights",
    "DEFAULT_REWARD_WEIGHTS",
    "ViolationType",
    "FiningSystem",
    "DEFAULT_FINING_SYSTEM",
    
    # Curriculum
    "CurriculumStage",
    "CURRICULUM_STAGES",
    "get_current_stage",
    
    # ADAS
    "TACCConfig",
    "AEBConfig",
    "LKAConfig",
    "BlindSpotConfig",
    "ParkingAssistConfig",
    "DEFAULT_TACC",
    "DEFAULT_AEB",
    "DEFAULT_LKA",
    "DEFAULT_BLIND_SPOT",
    "DEFAULT_PARKING_ASSIST",
    
    # Colors
    "ColorScheme",
    "DEFAULT_COLORS",
    "DARK_COLORS",
    
    # Debug
    "DebugConfig",
    "DEFAULT_DEBUG",
    
    # Paths
    "Paths",
    
    # Utilities
    "validate_config",
    "KM_H_TO_M_S",
    "M_S_TO_KM_H",
    "DEG_TO_RAD",
    "RAD_TO_DEG",
    "DEFAULT_RANDOM_SEED",
]
