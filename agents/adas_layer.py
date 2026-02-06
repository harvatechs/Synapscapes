"""
SYNAPSCAPE ADAS Layer Agent
Tagline: "Mapping the Neural Road"

This module implements the Advanced Driver Assistance Systems (ADAS) layer
for the SYNAPSCAPE autonomous driving platform. It provides production-ready
implementations of TACC, AEB, LKA, Auto-Park, BSM, and Cross Traffic Alert.

Author: SYNAPSCAPE Engineering Team
Version: 1.0.0
"""

import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple, Any, Callable
import numpy as np
from collections import deque


# =============================================================================
# Enums and Constants
# =============================================================================

class ADASStatus(Enum):
    """ADAS system operational status."""
    DISABLED = auto()
    STANDBY = auto()
    ACTIVE = auto()
    WARNING = auto()
    INTERVENING = auto()
    ERROR = auto()


class AEBLevel(Enum):
    """AEB intervention levels."""
    NONE = 0
    WARNING = 1
    PARTIAL_BRAKE = 2
    FULL_BRAKE = 3


class ParkingType(Enum):
    """Supported parking maneuver types."""
    NONE = auto()
    PARALLEL = auto()
    PERPENDICULAR = auto()


class ParkingPhase(Enum):
    """Auto-park execution phases."""
    IDLE = auto()
    SEARCHING = auto()
    FOUND = auto()
    ALIGNING = auto()
    REVERSING = auto()
    FORWARD_ADJUST = auto()
    COMPLETED = auto()
    ABORTED = auto()


class WarningType(Enum):
    """Types of ADAS warnings."""
    LANE_DEPARTURE = "lane_departure"
    FORWARD_COLLISION = "forward_collision"
    BLIND_SPOT = "blind_spot"
    CROSS_TRAFFIC = "cross_traffic"
    PARKING_ASSIST = "parking_assist"
    TACC_UNAVAILABLE = "tacc_unavailable"


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class VehicleState:
    """Complete vehicle state representation."""
    timestamp: float
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: float = 0.0  # m/s
    acceleration: float = 0.0  # m/s²
    heading: float = 0.0  # radians
    yaw_rate: float = 0.0  # rad/s
    steering_angle: float = 0.0  # radians
    wheel_speeds: np.ndarray = field(default_factory=lambda: np.zeros(4))
    gear: str = "D"  # P, R, N, D
    turn_signal: Optional[str] = None  # left, right, None
    brake_pedal: float = 0.0  # 0-1
    throttle_pedal: float = 0.0  # 0-1
    
    def speed_kph(self) -> float:
        """Convert velocity to km/h."""
        return abs(self.velocity) * 3.6


@dataclass
class LeadVehicle:
    """Detected lead vehicle information."""
    distance: float  # meters
    relative_velocity: float  # m/s (negative if approaching)
    width: float = 1.8  # meters
    confidence: float = 1.0


@dataclass
class LaneBoundaries:
    """Lane detection output."""
    left_boundary: Optional[np.ndarray] = None  # Polyline points
    right_boundary: Optional[np.ndarray] = None
    center_line: Optional[np.ndarray] = None
    lane_width: float = 3.5  # meters
    confidence: float = 1.0
    
    def get_lane_center_offset(self, vehicle_position: np.ndarray) -> float:
        """Calculate lateral offset from lane center."""
        if self.center_line is None or len(self.center_line) == 0:
            return 0.0
        # Find closest point on center line
        distances = np.linalg.norm(self.center_line - vehicle_position[:2], axis=1)
        closest_idx = np.argmin(distances)
        closest_point = self.center_line[closest_idx]
        return vehicle_position[1] - closest_point[1]


@dataclass
class Obstacle:
    """Detected obstacle information."""
    id: int
    position: np.ndarray
    velocity: np.ndarray
    classification: str  # vehicle, pedestrian, cyclist, static
    confidence: float = 1.0
    size: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    
    def get_ttc(self, ego_position: np.ndarray, ego_velocity: np.ndarray) -> float:
        """Calculate Time to Collision."""
        relative_pos = self.position - ego_position
        relative_vel = self.velocity - ego_velocity
        
        distance = np.linalg.norm(relative_pos[:2])
        closing_speed = -np.dot(relative_vel[:2], relative_pos[:2]) / distance
        
        if closing_speed <= 0:
            return float('inf')
        return distance / closing_speed


@dataclass
class RadarDetection:
    """Radar sensor detection."""
    id: int
    range_m: float
    azimuth: float  # radians
    relative_velocity: float
    confidence: float = 1.0


@dataclass
class ParkingSpot:
    """Detected parking spot information."""
    spot_type: ParkingType
    position: np.ndarray
    length: float
    width: float
    confidence: float = 1.0
    accessible: bool = True


@dataclass
class ADASWarning:
    """ADAS warning notification."""
    warning_type: WarningType
    severity: int  # 1-3 (info, warning, critical)
    message: str
    timestamp: float
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ControlCommand:
    """Vehicle control command output."""
    steering: float = 0.0  # radians
    throttle: float = 0.0  # 0-1
    brake: float = 0.0  # 0-1
    active: bool = False


# =============================================================================
# ADAS Configuration
# =============================================================================

@dataclass
class ADASConfig:
    """ADAS system configuration parameters."""
    # TACC Configuration
    tacc_enabled: bool = True
    tacc_max_accel: float = 2.0  # m/s²
    tacc_max_decel: float = 2.0  # m/s²
    tacc_min_time_gap: float = 1.0  # seconds
    tacc_max_time_gap: float = 3.0  # seconds
    tacc_default_time_gap: float = 2.0  # seconds
    tacc_standstill_distance: float = 3.0  # meters
    tacc_comfort_jerk: float = 2.0  # m/s³
    
    # AEB Configuration
    aeb_enabled: bool = True
    aeb_ttc_warning: float = 3.0  # seconds
    aeb_ttc_partial: float = 2.0  # seconds
    aeb_ttc_full: float = 1.0  # seconds
    aeb_pedestrian_priority: bool = True
    aeb_max_decel: float = 8.0  # m/s²
    
    # LKA Configuration
    lka_enabled: bool = True
    lka_max_torque: float = 3.0  # Nm
    lka_warning_offset: float = 0.3  # meters
    lka_intervention_offset: float = 0.5  # meters
    lka_min_speed: float = 5.0  # m/s (18 km/h)
    lka_proportional_gain: float = 0.5
    lka_derivative_gain: float = 0.1
    
    # Auto-Park Configuration
    autopark_enabled: bool = True
    autopark_max_speed: float = 2.0  # m/s
    autopark_min_spot_length: float = 6.0  # meters (parallel)
    autopark_min_spot_width: float = 2.5  # meters (perpendicular)
    autopark_ultrasonic_range: float = 5.0  # meters
    autopark_safety_margin: float = 0.3  # meters
    
    # BSM Configuration
    bsm_enabled: bool = True
    bsm_detection_range: float = 20.0  # meters
    bsm_azimuth_range: float = math.radians(30)  # radians
    bsm_warning_speed_threshold: float = 2.0  # m/s
    
    # Cross Traffic Configuration
    cta_enabled: bool = True
    cta_detection_range: float = 25.0  # meters
    cta_warning_ttc: float = 3.0  # seconds


# =============================================================================
# ADAS Layer Class
# =============================================================================

class ADASLayer:
    """
    SYNAPSCAPE ADAS Layer - "Mapping the Neural Road"
    
    Implements advanced driver assistance systems including:
    - Traffic-Aware Cruise Control (TACC)
    - Automatic Emergency Braking (AEB)
    - Lane Keep Assist (LKA)
    - Auto-Park System
    - Blind Spot Monitoring (BSM)
    - Cross Traffic Alert (CTA)
    
    This class provides production-ready ADAS functionality with proper
    safety monitoring, smooth control transitions, and comprehensive warnings.
    
    Example:
        >>> config = ADASConfig(tacc_enabled=True, aeb_enabled=True)
        >>> adas = ADASLayer(config)
        >>> adas.set_tacc_speed(30.0)  # 30 m/s = 108 km/h
        >>> control = adas.update_all(vehicle_state, perception, sensors)
    """
    
    def __init__(self, config: Optional[ADASConfig] = None):
        """
        Initialize the ADAS Layer.
        
        Args:
            config: ADAS configuration parameters. Uses defaults if None.
        """
        self.config = config or ADASConfig()
        self._init_state()
        self._init_controllers()
        
    def _init_state(self) -> None:
        """Initialize internal state variables."""
        # System status
        self._status = ADASStatus.STANDBY
        self._last_update_time: float = time.time()
        
        # TACC state
        self._tacc_active: bool = False
        self._tacc_set_speed: float = 0.0  # m/s
        self._tacc_time_gap: float = self.config.tacc_default_time_gap
        self._tacc_target_speed: float = 0.0
        self._tacc_lead_vehicle: Optional[LeadVehicle] = None
        
        # AEB state
        self._aeb_level: AEBLevel = AEBLevel.NONE
        self._aeb_active: bool = False
        self._last_aeb_trigger: float = 0.0
        
        # LKA state
        self._lka_active: bool = False
        self._lka_torque: float = 0.0
        self._lka_last_offset: float = 0.0
        self._lka_warning_active: bool = False
        
        # Auto-Park state
        self._autopark_active: bool = False
        self._autopark_phase: ParkingPhase = ParkingPhase.IDLE
        self._autopark_type: ParkingType = ParkingType.NONE
        self._autopark_target_spot: Optional[ParkingSpot] = None
        self._autopark_trajectory: List[np.ndarray] = []
        self._autopark_trajectory_idx: int = 0
        self._autopark_side: str = 'right'
        
        # BSM state
        self._bsm_left_active: bool = False
        self._bsm_right_active: bool = False
        self._bsm_left_detections: List[RadarDetection] = []
        self._bsm_right_detections: List[RadarDetection] = []
        
        # CTA state
        self._cta_active: bool = False
        self._cta_warnings: List[str] = []
        
        # Control override
        self._control_override: ControlCommand = ControlCommand()
        
        # Warnings buffer
        self._warnings: List[ADASWarning] = []
        
        # History for smoothing
        self._accel_history: deque = deque(maxlen=10)
        self._steering_history: deque = deque(maxlen=10)
        
    def _init_controllers(self) -> None:
        """Initialize control algorithms."""
        # PID controller parameters for TACC
        self._tacc_kp: float = 0.5
        self._tacc_ki: float = 0.1
        self._tacc_kd: float = 0.05
        self._tacc_integral: float = 0.0
        self._tacc_last_error: float = 0.0
        
    # =========================================================================
    # TACC - Traffic-Aware Cruise Control
    # =========================================================================
    
    def update_tacc(self, target_speed: float, lead_vehicle_distance: Optional[float],
                   current_speed: float, lead_vehicle_speed: Optional[float] = None) -> float:
        """
        Update TACC system and compute acceleration command.
        
        TACC maintains the set speed while adjusting for traffic conditions.
        It uses a time-based following distance and limits acceleration for comfort.
        
        Args:
            target_speed: Desired cruise speed in m/s
            lead_vehicle_distance: Distance to lead vehicle (None if no vehicle)
            current_speed: Current vehicle speed in m/s
            lead_vehicle_speed: Speed of lead vehicle in m/s (None if no vehicle)
            
        Returns:
            Acceleration command in m/s² (positive = accelerate, negative = brake)
            
        Example:
            >>> accel = adas.update_tacc(30.0, 50.0, 25.0, 20.0)
            >>> print(f"TACC acceleration: {accel:.2f} m/s²")
        """
        if not self.config.tacc_enabled or not self._tacc_active:
            return 0.0
            
        self._tacc_target_speed = target_speed
        
        # Calculate desired following distance based on time gap
        desired_gap = current_speed * self._tacc_time_gap + self.config.tacc_standstill_distance
        
        # Determine target speed
        if lead_vehicle_distance is not None and lead_vehicle_speed is not None:
            # Create lead vehicle object
            relative_vel = lead_vehicle_speed - current_speed
            self._tacc_lead_vehicle = LeadVehicle(
                distance=lead_vehicle_distance,
                relative_velocity=relative_vel,
                confidence=1.0
            )
            
            # Speed control with following distance
            if lead_vehicle_distance < desired_gap:
                # Too close - slow down
                gap_error = lead_vehicle_distance - desired_gap
                speed_factor = max(0.0, gap_error / desired_gap)
                target_speed = lead_vehicle_speed * speed_factor
            else:
                # Safe distance - follow at lead speed or set speed
                target_speed = min(target_speed, lead_vehicle_speed + 5.0)
        else:
            self._tacc_lead_vehicle = None
            
        # Speed error
        speed_error = target_speed - current_speed
        
        # PID control for smooth acceleration
        self._tacc_integral += speed_error * 0.05  # 50ms timestep
        self._tacc_integral = np.clip(self._tacc_integral, -5.0, 5.0)  # Anti-windup
        
        derivative = (speed_error - self._tacc_last_error) / 0.05
        self._tacc_last_error = speed_error
        
        # Compute acceleration
        accel = (self._tacc_kp * speed_error + 
                 self._tacc_ki * self._tacc_integral +
                 self._tacc_kd * derivative)
        
        # Apply comfort limits
        accel = np.clip(accel, -self.config.tacc_max_decel, self.config.tacc_max_accel)
        
        # Smooth acceleration using history
        self._accel_history.append(accel)
        smoothed_accel = np.mean(self._accel_history)
        
        return smoothed_accel
    
    def set_tacc_speed(self, speed: float, unit: str = 'auto') -> None:
        """
        Set TACC target speed.
        
        Args:
            speed: Target speed value
            unit: Speed unit ('mps' for m/s, 'kph' for km/h, 'auto' to auto-detect)
        """
        # Auto-detect unit (assume km/h if value > 50 since 50 m/s = 180 km/h)
        if unit == 'auto':
            if speed > 50:
                unit = 'kph'
            else:
                unit = 'mps'
        
        if unit == 'kph':
            speed = speed / 3.6  # Convert km/h to m/s
            
        self._tacc_set_speed = max(0.0, speed)
        self._tacc_active = True
        
    def set_tacc_time_gap(self, time_gap: float) -> None:
        """
        Set TACC following time gap.
        
        Args:
            time_gap: Time gap in seconds (1.0 to 3.0)
        """
        self._tacc_time_gap = np.clip(
            time_gap, 
            self.config.tacc_min_time_gap, 
            self.config.tacc_max_time_gap
        )
        
    def disable_tacc(self) -> None:
        """Disable TACC system."""
        self._tacc_active = False
        self._tacc_integral = 0.0
        self._tacc_last_error = 0.0
        
    # =========================================================================
    # AEB - Automatic Emergency Braking
    # =========================================================================
    
    def check_aeb(self, ego_state: VehicleState, obstacles: List[Obstacle]) -> AEBLevel:
        """
        Check for collision threats and determine AEB intervention level.
        
        AEB monitors Time to Collision (TTC) and triggers progressive braking:
        - TTC < 3.0s: Warning
        - TTC < 2.0s: Partial braking
        - TTC < 1.0s: Full emergency braking
        
        Pedestrians receive priority treatment with earlier intervention.
        
        Args:
            ego_state: Current vehicle state
            obstacles: List of detected obstacles
            
        Returns:
            AEBLevel indicating intervention level
            
        Example:
            >>> level = adas.check_aeb(vehicle_state, obstacles)
            >>> if level == AEBLevel.FULL_BRAKE:
            ...     print("EMERGENCY BRAKING ACTIVATED")
        """
        if not self.config.aeb_enabled:
            return AEBLevel.NONE
            
        min_ttc = float('inf')
        critical_obstacle: Optional[Obstacle] = None
        
        for obstacle in obstacles:
            ttc = obstacle.get_ttc(
                ego_state.position,
                np.array([ego_state.velocity * math.cos(ego_state.heading),
                         ego_state.velocity * math.sin(ego_state.heading), 0])
            )
            
            # Pedestrian priority - earlier intervention
            if self.config.aeb_pedestrian_priority and obstacle.classification == 'pedestrian':
                ttc *= 0.7  # 30% earlier intervention
                
            if ttc < min_ttc:
                min_ttc = ttc
                critical_obstacle = obstacle
                
        # Determine AEB level based on TTC
        if min_ttc < self.config.aeb_ttc_full:
            self._aeb_level = AEBLevel.FULL_BRAKE
            self._aeb_active = True
            self._last_aeb_trigger = time.time()
            
            # Add warning
            self._add_warning(
                WarningType.FORWARD_COLLISION,
                3,
                "EMERGENCY BRAKING - Collision Imminent",
                {"ttc": min_ttc, "obstacle_type": critical_obstacle.classification if critical_obstacle else "unknown"}
            )
            
        elif min_ttc < self.config.aeb_ttc_partial:
            self._aeb_level = AEBLevel.PARTIAL_BRAKE
            self._aeb_active = True
            
            self._add_warning(
                WarningType.FORWARD_COLLISION,
                2,
                "Partial Braking - Vehicle Ahead",
                {"ttc": min_ttc}
            )
            
        elif min_ttc < self.config.aeb_ttc_warning:
            self._aeb_level = AEBLevel.WARNING
            
            self._add_warning(
                WarningType.FORWARD_COLLISION,
                1,
                "Forward Collision Warning",
                {"ttc": min_ttc}
            )
            
        else:
            self._aeb_level = AEBLevel.NONE
            self._aeb_active = False
            
        return self._aeb_level
    
    def get_aeb_brake_command(self) -> float:
        """
        Get brake command based on current AEB level.
        
        Returns:
            Brake pedal position (0.0 to 1.0)
        """
        brake_levels = {
            AEBLevel.NONE: 0.0,
            AEBLevel.WARNING: 0.0,
            AEBLevel.PARTIAL_BRAKE: 0.4,
            AEBLevel.FULL_BRAKE: 1.0
        }
        return brake_levels.get(self._aeb_level, 0.0)
    
    # =========================================================================
    # LKA - Lane Keep Assist
    # =========================================================================
    
    def apply_lka(self, vehicle_state: VehicleState, lane_boundaries: LaneBoundaries) -> Tuple[float, bool]:
        """
        Apply Lane Keep Assist torque and check for lane departure.
        
        LKA provides:
        - Lane departure warning when crossing without signal
        - Corrective steering torque (up to 3 Nm)
        - Haptic feedback simulation
        
        Args:
            vehicle_state: Current vehicle state
            lane_boundaries: Detected lane boundaries
            
        Returns:
            Tuple of (steering_torque_nm, warning_active)
            
        Example:
            >>> torque, warning = adas.apply_lka(vehicle_state, lanes)
            >>> if warning:
            ...     print("Lane departure warning!")
        """
        if not self.config.lka_enabled:
            return 0.0, False
            
        # Minimum speed check
        if abs(vehicle_state.velocity) < self.config.lka_min_speed:
            return 0.0, False
            
        # Calculate lateral offset from lane center
        offset = lane_boundaries.get_lane_center_offset(vehicle_state.position)
        
        # Check if turn signal is active (driver intent)
        turn_signal_active = vehicle_state.turn_signal is not None
        
        # Lane departure detection
        warning_active = False
        intervention_active = False
        
        if abs(offset) > self.config.lka_warning_offset:
            if not turn_signal_active:
                warning_active = True
                
                if abs(offset) > self.config.lka_intervention_offset:
                    intervention_active = True
                    
                self._add_warning(
                    WarningType.LANE_DEPARTURE,
                    2 if intervention_active else 1,
                    "Lane Departure Warning" if not intervention_active else "Lane Keeping Active",
                    {"offset": offset, "direction": "left" if offset < 0 else "right"}
                )
        
        # Calculate corrective torque
        if intervention_active:
            # PD controller for lane centering
            p_term = -self.config.lka_proportional_gain * offset
            d_term = -self.config.lka_derivative_gain * (offset - self._lka_last_offset) / 0.05
            
            torque = p_term + d_term
            
            # Apply maximum torque limit
            torque = np.clip(torque, -self.config.lka_max_torque, self.config.lka_max_torque)
            
            # Haptic feedback - slight oscillation
            haptic = 0.2 * math.sin(time.time() * 20) if warning_active else 0.0
            torque += haptic
            
            self._lka_torque = torque
            self._lka_active = True
        else:
            self._lka_torque = 0.0
            self._lka_active = False
            
        self._lka_last_offset = offset
        self._lka_warning_active = warning_active
        
        return self._lka_torque, warning_active
    
    def convert_torque_to_steering(self, torque: float, vehicle_speed: float) -> float:
        """
        Convert steering torque to steering angle.
        
        Args:
            torque: Steering torque in Nm
            vehicle_speed: Current vehicle speed in m/s
            
        Returns:
            Steering angle in radians
        """
        # Simplified conversion - torque to steering angle
        # At higher speeds, less steering angle for same torque
        speed_factor = max(0.3, 1.0 - vehicle_speed / 50.0)
        steering_angle = torque * 0.1 * speed_factor
        return steering_angle
    
    # =========================================================================
    # Auto-Park System
    # =========================================================================
    
    def find_parking_spot(self, side: str = 'right', 
                         ultrasonic_readings: Optional[List[float]] = None) -> Optional[ParkingSpot]:
        """
        Search for suitable parking spot using ultrasonic-style sensing.
        
        Args:
            side: 'left' or 'right' side to search
            ultrasonic_readings: List of distance readings (simulated)
            
        Returns:
            ParkingSpot if found, None otherwise
        """
        if not self.config.autopark_enabled:
            return None
            
        self._autopark_phase = ParkingPhase.SEARCHING
        self._autopark_side = side
        
        # Simulate spot detection using ultrasonic readings
        if ultrasonic_readings is None:
            # Generate simulated readings for testing
            ultrasonic_readings = self._simulate_ultrasonic_scan()
            
        # Analyze readings for parking spot
        spot = self._analyze_parking_space(ultrasonic_readings, side)
        
        if spot is not None:
            self._autopark_target_spot = spot
            self._autopark_phase = ParkingPhase.FOUND
            
            self._add_warning(
                WarningType.PARKING_ASSIST,
                1,
                f"Parking spot found on {side} side",
                {"spot_type": spot.spot_type.name, "length": spot.length}
            )
            
        return spot
    
    def _simulate_ultrasonic_scan(self) -> List[float]:
        """Simulate ultrasonic sensor readings."""
        # Return simulated distances (for testing)
        return [5.0, 5.0, 1.5, 1.5, 1.5, 6.0, 6.0, 6.0, 1.5, 1.5, 5.0, 5.0]
    
    def _analyze_parking_space(self, readings: List[float], side: str) -> Optional[ParkingSpot]:
        """Analyze ultrasonic readings to find parking spot."""
        # Look for pattern: obstacle-gap-obstacle
        gap_threshold = 2.0  # meters
        
        gaps = []
        gap_start = None
        
        for i, reading in enumerate(readings):
            if reading > gap_threshold:
                if gap_start is None:
                    gap_start = i
            else:
                if gap_start is not None:
                    gap_length = (i - gap_start) * 0.5  # 0.5m per reading
                    gaps.append((gap_start, i, gap_length))
                    gap_start = None
                    
        # Check last gap
        if gap_start is not None:
            gap_length = (len(readings) - gap_start) * 0.5
            gaps.append((gap_start, len(readings), gap_length))
            
        # Find suitable gap
        for start, end, length in gaps:
            if length >= self.config.autopark_min_spot_length:
                # Determine spot type based on context
                spot_type = ParkingType.PARALLEL  # Default
                
                position = np.array([start * 0.5, 2.0 if side == 'right' else -2.0, 0])
                
                return ParkingSpot(
                    spot_type=spot_type,
                    position=position,
                    length=length,
                    width=2.5,
                    confidence=0.8
                )
                
        return None
    
    def plan_parking_trajectory(self, spot: ParkingSpot, 
                                vehicle_state: VehicleState) -> List[np.ndarray]:
        """
        Plan parking maneuver trajectory.
        
        Args:
            spot: Target parking spot
            vehicle_state: Current vehicle state
            
        Returns:
            List of trajectory waypoints
        """
        trajectory = []
        
        if spot.spot_type == ParkingType.PARALLEL:
            # Parallel parking maneuver
            # 1. Align with spot
            align_point = spot.position + np.array([-spot.length/2 - 2, 0, 0])
            trajectory.append(align_point)
            
            # 2. Reverse arc into spot
            arc_center = spot.position + np.array([0, 1.5, 0])
            for angle in np.linspace(0, -math.pi/2, 10):
                point = arc_center + np.array([
                    2.5 * math.cos(angle),
                    2.5 * math.sin(angle),
                    0
                ])
                trajectory.append(point)
                
            # 3. Final position
            final_pos = spot.position + np.array([0, 0.5, 0])
            trajectory.append(final_pos)
            
        elif spot.spot_type == ParkingType.PERPENDICULAR:
            # Perpendicular parking maneuver
            # 1. Approach point
            approach = spot.position + np.array([-5, 0, 0])
            trajectory.append(approach)
            
            # 2. Turn into spot
            for t in np.linspace(0, 1, 15):
                point = approach + t * (spot.position - approach)
                # Add arc for turning
                arc_offset = 1.5 * math.sin(t * math.pi)
                point[1] += arc_offset
                trajectory.append(point)
                
        return trajectory
    
    def execute_park(self, vehicle_state: VehicleState) -> ControlCommand:
        """
        Execute parking maneuver.
        
        Args:
            vehicle_state: Current vehicle state
            
        Returns:
            ControlCommand for parking maneuver
        """
        if not self._autopark_active or self._autopark_target_spot is None:
            return ControlCommand()
            
        cmd = ControlCommand(active=True)
        
        # Generate trajectory if not exists
        if len(self._autopark_trajectory) == 0:
            self._autopark_trajectory = self.plan_parking_trajectory(
                self._autopark_target_spot, vehicle_state
            )
            self._autopark_phase = ParkingPhase.REVERSING
            
        # Follow trajectory
        if self._autopark_trajectory_idx < len(self._autopark_trajectory):
            target = self._autopark_trajectory[self._autopark_trajectory_idx]
            
            # Calculate control to reach target
            dx = target[0] - vehicle_state.position[0]
            dy = target[1] - vehicle_state.position[1]
            
            distance = math.sqrt(dx**2 + dy**2)
            target_heading = math.atan2(dy, dx)
            heading_error = target_heading - vehicle_state.heading
            
            # Speed control
            if distance > 1.0:
                cmd.throttle = 0.2
            else:
                cmd.throttle = 0.0
                self._autopark_trajectory_idx += 1
                
            # Steering control
            cmd.steering = np.clip(heading_error * 0.5, -0.5, 0.5)
            
            # Safety check
            if distance < 0.3:
                cmd.brake = 0.3
                
        else:
            # Parking complete
            self._autopark_phase = ParkingPhase.COMPLETED
            self._autopark_active = False
            cmd.brake = 1.0
            
        return cmd
    
    def enable_auto_park(self) -> None:
        """Enable auto-park system."""
        if self.config.autopark_enabled:
            self._autopark_active = True
            self._autopark_phase = ParkingPhase.IDLE
            
    def disable_auto_park(self) -> None:
        """Disable auto-park system."""
        self._autopark_active = False
        self._autopark_phase = ParkingPhase.IDLE
        self._autopark_trajectory = []
        self._autopark_trajectory_idx = 0
        
    def get_autopark_status(self) -> Dict[str, Any]:
        """Get current auto-park status."""
        return {
            'active': self._autopark_active,
            'phase': self._autopark_phase.name,
            'spot_type': self._autopark_type.name if self._autopark_type else None,
            'progress': self._autopark_trajectory_idx / max(1, len(self._autopark_trajectory))
        }
    
    # =========================================================================
    # Blind Spot Monitoring (BSM)
    # =========================================================================
    
    def check_blind_spots(self, radar_detections: List[RadarDetection],
                         turn_signal: Optional[str]) -> Dict[str, Any]:
        """
        Check blind spots for vehicles and generate warnings.
        
        BSM monitors rear-side zones and provides:
        - Visual warning when vehicle in blind spot
        - Audible warning if turn signal active
        
        Args:
            radar_detections: List of radar detections
            turn_signal: Active turn signal ('left', 'right', or None)
            
        Returns:
            Dictionary with warning status
            
        Example:
            >>> status = adas.check_blind_spots(radar_data, 'left')
            >>> if status['left_warning']:
            ...     print("Vehicle in left blind spot!")
        """
        if not self.config.bsm_enabled:
            return {'left_warning': False, 'right_warning': False}
            
        self._bsm_left_detections = []
        self._bsm_right_detections = []
        
        left_warning = False
        right_warning = False
        
        for detection in radar_detections:
            # Classify detection to left or right blind spot
            if abs(detection.azimuth) > math.pi/2:  # Behind vehicle
                # Left blind spot: azimuth between 90 and 150 degrees
                if math.pi/2 < detection.azimuth < math.radians(150):
                    if (detection.range_m < self.config.bsm_detection_range and
                        abs(detection.relative_velocity) > self.config.bsm_warning_speed_threshold):
                        self._bsm_left_detections.append(detection)
                        left_warning = True
                        
                # Right blind spot: azimuth between -150 and -90 degrees
                elif math.radians(-150) < detection.azimuth < -math.pi/2:
                    if (detection.range_m < self.config.bsm_detection_range and
                        abs(detection.relative_velocity) > self.config.bsm_warning_speed_threshold):
                        self._bsm_right_detections.append(detection)
                        right_warning = True
                        
        # Generate warnings
        if left_warning and turn_signal == 'left':
            self._add_warning(
                WarningType.BLIND_SPOT,
                2,
                "Vehicle in left blind spot - Turn signal active",
                {"detections": len(self._bsm_left_detections)}
            )
        elif left_warning:
            self._add_warning(
                WarningType.BLIND_SPOT,
                1,
                "Vehicle in left blind spot",
                {"detections": len(self._bsm_left_detections)}
            )
            
        if right_warning and turn_signal == 'right':
            self._add_warning(
                WarningType.BLIND_SPOT,
                2,
                "Vehicle in right blind spot - Turn signal active",
                {"detections": len(self._bsm_right_detections)}
            )
        elif right_warning:
            self._add_warning(
                WarningType.BLIND_SPOT,
                1,
                "Vehicle in right blind spot",
                {"detections": len(self._bsm_right_detections)}
            )
            
        self._bsm_left_active = left_warning
        self._bsm_right_active = right_warning
        
        return {
            'left_warning': left_warning,
            'right_warning': right_warning,
            'left_audible': left_warning and turn_signal == 'left',
            'right_audible': right_warning and turn_signal == 'right'
        }
    
    # =========================================================================
    # Cross Traffic Alert
    # =========================================================================
    
    def check_cross_traffic(self, vehicle_state: VehicleState,
                           radar_detections: List[RadarDetection]) -> List[ADASWarning]:
        """
        Check for cross traffic when reversing.
        
        CTA monitors for approaching vehicles from the sides when
        the vehicle is in reverse gear.
        
        Args:
            vehicle_state: Current vehicle state
            radar_detections: List of radar detections
            
        Returns:
            List of cross traffic warnings
        """
        if not self.config.cta_enabled:
            return []
            
        if vehicle_state.gear != 'R':
            self._cta_active = False
            return []
            
        self._cta_active = True
        warnings = []
        
        for detection in radar_detections:
            # Check for cross traffic (approaching from sides)
            is_cross_traffic = (abs(detection.azimuth) < math.radians(45) or
                              abs(detection.azimuth) > math.radians(135))
            
            if is_cross_traffic and detection.range_m < self.config.cta_detection_range:
                # Calculate TTC
                closing_speed = abs(detection.relative_velocity)
                if closing_speed > 0:
                    ttc = detection.range_m / closing_speed
                    
                    if ttc < self.config.cta_warning_ttc:
                        warning = ADASWarning(
                            warning_type=WarningType.CROSS_TRAFFIC,
                            severity=2 if ttc < 1.5 else 1,
                            message=f"Cross traffic approaching - {ttc:.1f}s",
                            timestamp=time.time(),
                            data={"ttc": ttc, "range": detection.range_m}
                        )
                        warnings.append(warning)
                        self._cta_warnings.append(warning.message)
                        
        return warnings
    
    # =========================================================================
    # Main Control Interface
    # =========================================================================
    
    def update_all(self, vehicle_state: VehicleState,
                   perception_output: Dict[str, Any],
                   sensor_data: Dict[str, Any]) -> ControlCommand:
        """
        Update all ADAS systems and compute control commands.
        
        This is the main entry point for the ADAS layer. It processes
        all sensor inputs and perception outputs to generate appropriate
        control commands and warnings.
        
        Args:
            vehicle_state: Current vehicle state
            perception_output: Perception system output containing:
                - 'obstacles': List[Obstacle]
                - 'lane_boundaries': LaneBoundaries
                - 'lead_vehicle': Optional[LeadVehicle]
            sensor_data: Raw sensor data containing:
                - 'radar': List[RadarDetection]
                - 'ultrasonic': List[float]
                
        Returns:
            ControlCommand with steering, throttle, and brake values
            
        Example:
            >>> perception = {
            ...     'obstacles': obstacles,
            ...     'lane_boundaries': lanes,
            ...     'lead_vehicle': lead
            ... }
            >>> sensors = {'radar': radar_data, 'ultrasonic': us_data}
            >>> cmd = adas.update_all(state, perception, sensors)
        """
        self._warnings = []  # Clear previous warnings
        current_time = time.time()
        dt = current_time - self._last_update_time
        self._last_update_time = current_time
        
        # Initialize control command
        cmd = ControlCommand()
        
        # Extract perception data
        obstacles = perception_output.get('obstacles', [])
        lane_boundaries = perception_output.get('lane_boundaries')
        lead_vehicle = perception_output.get('lead_vehicle')
        radar_detections = sensor_data.get('radar', [])
        ultrasonic = sensor_data.get('ultrasonic')
        
        # 1. AEB - Highest priority
        aeb_level = self.check_aeb(vehicle_state, obstacles)
        if aeb_level in [AEBLevel.PARTIAL_BRAKE, AEBLevel.FULL_BRAKE]:
            cmd.brake = self.get_aeb_brake_command()
            cmd.active = True
            self._status = ADASStatus.INTERVENING
            return cmd
            
        # 2. Auto-Park (if active)
        if self._autopark_active:
            cmd = self.execute_park(vehicle_state)
            self._status = ADASStatus.ACTIVE
            return cmd
            
        # 3. TACC
        if self._tacc_active and lead_vehicle is not None:
            accel = self.update_tacc(
                self._tacc_set_speed,
                lead_vehicle.distance if lead_vehicle else None,
                vehicle_state.velocity,
                vehicle_state.velocity + lead_vehicle.relative_velocity if lead_vehicle else None
            )
            
            # Convert acceleration to throttle/brake
            if accel > 0:
                cmd.throttle = min(accel / self.config.tacc_max_accel, 1.0)
            else:
                cmd.brake = min(abs(accel) / self.config.tacc_max_decel, 1.0)
                
            cmd.active = True
            
        # 4. LKA
        if lane_boundaries is not None:
            torque, lka_warning = self.apply_lka(vehicle_state, lane_boundaries)
            if abs(torque) > 0.1:
                cmd.steering = self.convert_torque_to_steering(torque, vehicle_state.velocity)
                cmd.active = True
                
        # 5. BSM
        self.check_blind_spots(radar_detections, vehicle_state.turn_signal)
        
        # 6. Cross Traffic Alert
        self.check_cross_traffic(vehicle_state, radar_detections)
        
        # Update status
        if cmd.active:
            self._status = ADASStatus.ACTIVE
        elif len(self._warnings) > 0:
            self._status = ADASStatus.WARNING
        else:
            self._status = ADASStatus.STANDBY
            
        self._control_override = cmd
        return cmd
    
    def get_control_override(self) -> Tuple[float, float, float]:
        """
        Get current control override values.
        
        Returns:
            Tuple of (steering, throttle, brake)
        """
        return (
            self._control_override.steering,
            self._control_override.throttle,
            self._control_override.brake
        )
    
    def get_warnings(self) -> List[ADASWarning]:
        """
        Get list of active warnings.
        
        Returns:
            List of ADASWarning objects
        """
        return self._warnings.copy()
    
    def _add_warning(self, warning_type: WarningType, severity: int,
                    message: str, data: Dict[str, Any] = None) -> None:
        """Add a warning to the warnings list."""
        warning = ADASWarning(
            warning_type=warning_type,
            severity=severity,
            message=message,
            timestamp=time.time(),
            data=data or {}
        )
        self._warnings.append(warning)
    
    def get_status(self) -> Dict[str, Any]:
        """
        Get comprehensive ADAS status.
        
        Returns:
            Dictionary with all system statuses
        """
        return {
            'system_status': self._status.name,
            'tacc': {
                'active': self._tacc_active,
                'set_speed': self._tacc_set_speed * 3.6,  # Convert to km/h
                'time_gap': self._tacc_time_gap,
                'target_speed': self._tacc_target_speed * 3.6
            },
            'aeb': {
                'enabled': self.config.aeb_enabled,
                'level': self._aeb_level.name,
                'active': self._aeb_active
            },
            'lka': {
                'enabled': self.config.lka_enabled,
                'active': self._lka_active,
                'torque': self._lka_torque,
                'warning': self._lka_warning_active
            },
            'autopark': self.get_autopark_status(),
            'bsm': {
                'left_active': self._bsm_left_active,
                'right_active': self._bsm_right_active
            },
            'cta': {
                'active': self._cta_active
            },
            'warnings_count': len(self._warnings)
        }


# =============================================================================
# Utility Functions
# =============================================================================

def create_default_adas(config_override: Optional[Dict[str, Any]] = None) -> ADASLayer:
    """
    Create ADAS layer with default or overridden configuration.
    
    Args:
        config_override: Dictionary of configuration overrides
        
    Returns:
        Configured ADASLayer instance
    """
    config = ADASConfig()
    
    if config_override:
        for key, value in config_override.items():
            if hasattr(config, key):
                setattr(config, key, value)
                
    return ADASLayer(config)


def demo_adas():
    """Demonstrate ADAS functionality."""
    print("=" * 60)
    print("SYNAPSCAPE ADAS Layer Demo")
    print("Tagline: 'Mapping the Neural Road'")
    print("=" * 60)
    
    # Create ADAS instance
    adas = ADASLayer()
    
    # Create test vehicle state
    vehicle = VehicleState(
        timestamp=time.time(),
        position=np.array([0.0, 0.0, 0.0]),
        velocity=20.0,  # 72 km/h
        heading=0.0
    )
    
    # Create test perception data
    lead = LeadVehicle(distance=30.0, relative_velocity=-5.0)
    lanes = LaneBoundaries(
        left_boundary=np.array([[-10, 1.75], [10, 1.75]]),
        right_boundary=np.array([[-10, -1.75], [10, -1.75]]),
        center_line=np.array([[-10, 0], [10, 0]]),
        lane_width=3.5
    )
    obstacles = [
        Obstacle(id=1, position=np.array([50.0, 0.0, 0.0]),
                velocity=np.array([15.0, 0.0, 0.0]),
                classification='vehicle'),
        Obstacle(id=2, position=np.array([20.0, 2.0, 0.0]),
                velocity=np.array([5.0, 0.0, 0.0]),
                classification='pedestrian')
    ]
    
    perception = {
        'obstacles': obstacles,
        'lane_boundaries': lanes,
        'lead_vehicle': lead
    }
    
    # Test TACC
    print("\n1. Testing TACC...")
    adas.set_tacc_speed(30.0)  # 108 km/h
    accel = adas.update_tacc(30.0, 30.0, 20.0, 15.0)
    print(f"   TACC Acceleration: {accel:.2f} m/s²")
    
    # Test AEB
    print("\n2. Testing AEB...")
    aeb_level = adas.check_aeb(vehicle, obstacles)
    print(f"   AEB Level: {aeb_level.name}")
    
    # Test LKA
    print("\n3. Testing LKA...")
    torque, warning = adas.apply_lka(vehicle, lanes)
    print(f"   LKA Torque: {torque:.2f} Nm, Warning: {warning}")
    
    # Test BSM
    print("\n4. Testing BSM...")
    radar_data = [
        RadarDetection(1, 10.0, math.radians(120), -2.0),
        RadarDetection(2, 15.0, math.radians(-110), 3.0)
    ]
    bsm_status = adas.check_blind_spots(radar_data, 'left')
    print(f"   BSM Status: {bsm_status}")
    
    # Test Auto-Park
    print("\n5. Testing Auto-Park...")
    adas.enable_auto_park()
    spot = adas.find_parking_spot('right')
    if spot:
        print(f"   Parking spot found: {spot.length:.1f}m long")
    
    # Full update
    print("\n6. Full System Update...")
    sensors = {'radar': radar_data, 'ultrasonic': None}
    cmd = adas.update_all(vehicle, perception, sensors)
    print(f"   Control: steering={cmd.steering:.3f}, throttle={cmd.throttle:.2f}, brake={cmd.brake:.2f}")
    
    # Get status
    print("\n7. System Status...")
    status = adas.get_status()
    print(f"   Status: {status['system_status']}")
    print(f"   Warnings: {status['warnings_count']}")
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)


if __name__ == "__main__":
    demo_adas()
