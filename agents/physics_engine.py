"""
SYNAPSCAPE PhysicsEngine - "Mapping the Neural Road"

A comprehensive vehicle dynamics simulation engine for autonomous vehicles.
Implements realistic physics including Ackermann steering, Pacejka tire model,
suspension dynamics, and RK4 numerical integration.

Author: SYNAPSCAPE Team
"""

import numpy as np
from typing import Dict, Tuple, Optional, NamedTuple
from dataclasses import dataclass, field
from enum import Enum
import math


class DriveType(Enum):
    """Vehicle drive type configuration."""
    FWD = "front_wheel_drive"
    RWD = "rear_wheel_drive"
    AWD = "all_wheel_drive"


@dataclass
class VehicleParameters:
    """
    Vehicle physical parameters.
    
    All units in SI (meters, kg, seconds, radians).
    """
    # Mass and inertia
    mass: float = 1500.0  # kg
    moment_of_inertia_z: float = 2500.0  # kg*m^2 (yaw inertia)
    moment_of_inertia_x: float = 800.0   # kg*m^2 (roll inertia)
    moment_of_inertia_y: float = 2000.0  # kg*m^2 (pitch inertia)
    
    # Dimensions
    wheelbase: float = 2.7  # m (distance between axles)
    track_width_front: float = 1.55  # m
    track_width_rear: float = 1.55  # m
    cg_height: float = 0.5  # m (center of gravity height)
    
    # Steering
    steering_ratio: float = 15.0  # steering wheel to road wheel ratio
    max_steering_angle: float = np.pi / 6  # 30 degrees max road wheel angle
    
    # Aerodynamics
    drag_coefficient: float = 0.3
    frontal_area: float = 2.2  # m^2
    air_density: float = 1.225  # kg/m^3
    
    # Powertrain
    max_engine_force: float = 8000.0  # N
    max_brake_force: float = 15000.0  # N per axle
    drive_type: DriveType = DriveType.RWD
    
    # Rolling resistance
    rolling_resistance_coeff: float = 0.015
    
    # Suspension
    spring_stiffness_front: float = 35000.0  # N/m
    spring_stiffness_rear: float = 30000.0   # N/m
    damper_coeff_front: float = 3500.0       # N*s/m
    damper_coeff_rear: float = 3000.0        # N*s/m
    suspension_travel_max: float = 0.15      # m
    
    # Tire (Pacejka coefficients - typical values)
    tire_b: float = 7.0    # stiffness factor (reduced for stability)
    tire_c: float = 1.9    # shape factor
    tire_d: float = 0.9    # peak factor (reduced for stability)
    tire_e: float = 0.97   # curvature factor
    
    # Wheel properties
    wheel_radius: float = 0.33  # m
    wheel_inertia: float = 1.5  # kg*m^2
    
    def __post_init__(self):
        """Calculate derived parameters."""
        # CG position from axles
        self.cg_to_front_axle = self.wheelbase * 0.45  # slightly rear-biased
        self.cg_to_rear_axle = self.wheelbase * 0.55


@dataclass
class VehicleState:
    """
    Complete vehicle state representation.
    
    All values in SI units (m, m/s, rad, rad/s).
    """
    # Position and orientation (global frame)
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0  # heading angle
    
    # Velocities (vehicle frame unless noted)
    vx: float = 0.0  # longitudinal velocity
    vy: float = 0.0  # lateral velocity
    omega: float = 0.0  # yaw rate
    
    # Angular velocities
    roll: float = 0.0      # roll angle
    roll_rate: float = 0.0  # roll rate
    pitch: float = 0.0      # pitch angle
    pitch_rate: float = 0.0  # pitch rate
    
    # Wheel states
    wheel_speeds: np.ndarray = field(default_factory=lambda: np.zeros(4))  # FL, FR, RL, RR
    steering_angle: float = 0.0  # road wheel angle (after steering ratio)
    
    # Suspension compression (positive = compressed)
    suspension_z: np.ndarray = field(default_factory=lambda: np.zeros(4))
    suspension_z_dot: np.ndarray = field(default_factory=lambda: np.zeros(4))


class TireModel:
    """
    Pacejka Magic Formula tire model implementation.
    
    Models lateral and longitudinal tire forces with combined slip handling.
    """
    
    def __init__(self, params: VehicleParameters):
        self.params = params
        self.b = params.tire_b
        self.c = params.tire_c
        self.d = params.tire_d
        self.e = params.tire_e
        
    def calculate_lateral_force(self, slip_angle: float, normal_force: float, 
                                 friction_coeff: float = 1.0) -> float:
        """
        Calculate lateral tire force using Pacejka Magic Formula.
        
        Fy = D * sin(C * arctan(B * alpha - E * (B * alpha - arctan(B * alpha))))
        
        Args:
            slip_angle: Slip angle in radians
            normal_force: Normal force on tire in Newtons
            friction_coeff: Road friction coefficient (0-1)
            
        Returns:
            Lateral force in Newtons
        """
        # Scale peak factor by normal force and friction
        D = self.d * normal_force * friction_coeff
        
        # Magic Formula
        B_alpha = self.b * slip_angle
        
        # Handle numerical edge cases
        if abs(B_alpha) > 100:
            B_alpha = np.sign(B_alpha) * 100
            
        phi = self.c * np.arctan(B_alpha - self.e * (B_alpha - np.arctan(B_alpha)))
        Fy = D * np.sin(phi)
        
        return Fy
    
    def calculate_longitudinal_force(self, slip_ratio: float, normal_force: float,
                                      friction_coeff: float = 1.0) -> float:
        """
        Calculate longitudinal tire force (braking/acceleration).
        
        Uses similar Pacejka formulation for longitudinal slip.
        
        Args:
            slip_ratio: Longitudinal slip ratio (-1 to 1, 0 = free rolling)
            normal_force: Normal force on tire in Newtons
            friction_coeff: Road friction coefficient
            
        Returns:
            Longitudinal force in Newtons (positive = driving, negative = braking)
        """
        # Limit slip ratio for numerical stability
        slip_ratio = np.clip(slip_ratio, -1.0, 1.0)
        
        D = self.d * normal_force * friction_coeff
        B_kappa = self.b * slip_ratio
        
        phi = self.c * np.arctan(B_kappa - self.e * (B_kappa - np.arctan(B_kappa)))
        Fx = D * np.sin(phi)
        
        return Fx
    
    def calculate_combined_slip(self, slip_angle: float, slip_ratio: float,
                                 normal_force: float, friction_coeff: float = 1.0) -> Tuple[float, float]:
        """
        Calculate combined lateral and longitudinal forces.
        
        Uses friction ellipse concept for combined slip.
        
        Args:
            slip_angle: Lateral slip angle in radians
            slip_ratio: Longitudinal slip ratio
            normal_force: Normal force on tire
            friction_coeff: Road friction coefficient
            
        Returns:
            Tuple of (Fx, Fy) in Newtons
        """
        # Calculate pure slip forces
        Fy_pure = self.calculate_lateral_force(slip_angle, normal_force, friction_coeff)
        Fx_pure = self.calculate_longitudinal_force(slip_ratio, normal_force, friction_coeff)
        
        # Combined slip using friction ellipse
        # Scale forces when both slip angle and slip ratio are significant
        rho = np.sqrt(slip_ratio**2 + (np.tan(slip_angle))**2)
        
        if rho > 0.1:
            # Friction ellipse scaling
            scaling = 1.0 / (1.0 + 0.5 * rho)
            Fx_combined = Fx_pure * scaling
            Fy_combined = Fy_pure * scaling
        else:
            Fx_combined = Fx_pure
            Fy_combined = Fy_pure
            
        return Fx_combined, Fy_combined
    
    def calculate_slip_angle(self, vx: float, vy: float, steer_angle: float = 0.0) -> float:
        """
        Calculate tire slip angle.
        
        Slip angle is the angle between wheel heading and velocity vector.
        
        Args:
            vx: Longitudinal velocity (m/s)
            vy: Lateral velocity (m/s)
            steer_angle: Wheel steering angle (rad)
            
        Returns:
            Slip angle in radians
        """
        # Avoid division by zero
        if abs(vx) < 0.1:
            vx = np.sign(vx) * 0.1 if vx != 0 else 0.1
            
        # Velocity angle relative to wheel heading
        velocity_angle = np.arctan2(vy, vx)
        slip_angle = velocity_angle - steer_angle
        
        # Normalize to [-pi, pi]
        slip_angle = np.arctan2(np.sin(slip_angle), np.cos(slip_angle))
        
        return slip_angle
    
    def calculate_slip_ratio(self, vx: float, wheel_speed: float, wheel_radius: float) -> float:
        """
        Calculate longitudinal slip ratio.
        
        Args:
            vx: Longitudinal velocity (m/s)
            wheel_speed: Wheel angular velocity (rad/s)
            wheel_radius: Wheel radius (m)
            
        Returns:
            Slip ratio (-1 to 1, negative = braking, positive = accelerating)
        """
        v_wheel = wheel_speed * wheel_radius
        
        if abs(vx) < 0.1:
            # Low speed: use wheel speed difference
            if abs(v_wheel) < 0.1:
                return 0.0
            return (v_wheel - vx) / max(abs(v_wheel), 0.1)
        
        # Standard slip ratio definition
        slip_ratio = (v_wheel - vx) / abs(vx)
        
        return np.clip(slip_ratio, -1.0, 1.0)


class AckermannGeometry:
    """
    Ackermann steering geometry implementation.
    
    Models the kinematic relationship between steering input and wheel angles
    for proper turning without tire scrub.
    """
    
    def __init__(self, params: VehicleParameters):
        self.wheelbase = params.wheelbase
        self.track_width_front = params.track_width_front
        self.track_width_rear = params.track_width_rear
        self.steering_ratio = params.steering_ratio
        self.max_steering_angle = params.max_steering_angle
        
    def calculate_wheel_angles(self, steering_input: float) -> Tuple[float, float, float]:
        """
        Calculate inner, outer, and average front wheel angles.
        
        Args:
            steering_input: Steering wheel angle in radians
            
        Returns:
            Tuple of (inner_angle, outer_angle, average_angle) in radians
        """
        # Convert steering wheel angle to average road wheel angle
        avg_angle = steering_input / self.steering_ratio
        avg_angle = np.clip(avg_angle, -self.max_steering_angle, self.max_steering_angle)
        
        if abs(avg_angle) < 0.001:
            # Straight driving
            return 0.0, 0.0, 0.0
        
        # Calculate turning radius from average angle
        turning_radius = self.wheelbase / np.tan(abs(avg_angle))
        
        # Determine inner/outer based on steering direction
        turn_direction = np.sign(avg_angle)
        
        # Ackermann geometry: inner wheel turns more than outer
        # Using the geometry of the turning circle
        inner_radius = turning_radius - self.track_width_front / 2
        outer_radius = turning_radius + self.track_width_front / 2
        
        inner_angle = turn_direction * np.arctan(self.wheelbase / inner_radius)
        outer_angle = turn_direction * np.arctan(self.wheelbase / outer_radius)
        
        return inner_angle, outer_angle, avg_angle
    
    def calculate_turning_radius(self, steering_angle: float) -> float:
        """
        Calculate turning radius from steering angle.
        
        Args:
            steering_angle: Road wheel angle in radians
            
        Returns:
            Turning radius in meters (inf if straight)
        """
        if abs(steering_angle) < 0.001:
            return float('inf')
        
        return self.wheelbase / np.tan(abs(steering_angle))
    
    def get_wheel_steer_angles(self, steering_input: float) -> np.ndarray:
        """
        Get steering angles for all four wheels.
        
        Args:
            steering_input: Steering wheel angle in radians
            
        Returns:
            Array of [FL, FR, RL, RR] steering angles in radians
        """
        inner, outer, _ = self.calculate_wheel_angles(steering_input)
        
        # Front wheels steer (inner/outer depends on turn direction)
        if steering_input >= 0:  # Left turn
            return np.array([inner, outer, 0.0, 0.0])
        else:  # Right turn
            return np.array([outer, inner, 0.0, 0.0])


class SuspensionModel:
    """
    Quarter-car suspension model for each wheel.
    
    Models spring-damper dynamics with pitch and roll coupling.
    """
    
    def __init__(self, params: VehicleParameters):
        self.params = params
        
        # Spring and damper coefficients for each corner
        self.k = np.array([
            params.spring_stiffness_front,  # FL
            params.spring_stiffness_front,  # FR
            params.spring_stiffness_rear,   # RL
            params.spring_stiffness_rear    # RR
        ])
        
        self.c = np.array([
            params.damper_coeff_front,
            params.damper_coeff_front,
            params.damper_coeff_rear,
            params.damper_coeff_rear
        ])
        
        # Static normal forces (at rest)
        total_weight = params.mass * 9.81
        front_weight = total_weight * params.cg_to_rear_axle / params.wheelbase
        rear_weight = total_weight * params.cg_to_front_axle / params.wheelbase
        
        self.static_normal_forces = np.array([
            front_weight / 2,  # FL
            front_weight / 2,  # FR
            rear_weight / 2,   # RL
            rear_weight / 2    # RR
        ])
        
    def calculate_forces(self, suspension_z: np.ndarray, suspension_z_dot: np.ndarray,
                         longitudinal_accel: float, lateral_accel: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate suspension forces and normal forces on each tire.
        
        Args:
            suspension_z: Suspension compression for each wheel (m)
            suspension_z_dot: Suspension compression rate (m/s)
            longitudinal_accel: Vehicle longitudinal acceleration (m/s^2)
            lateral_accel: Vehicle lateral acceleration (m/s^2)
            
        Returns:
            Tuple of (suspension_forces, normal_forces) in Newtons
        """
        # Spring-damper forces
        F_spring = -self.k * suspension_z
        F_damper = -self.c * suspension_z_dot
        
        # Weight transfer due to acceleration
        # Longitudinal: rear wheels gain load during acceleration
        weight_transfer_long = (self.params.mass * longitudinal_accel * 
                               self.params.cg_height / self.params.wheelbase)
        
        # Lateral: outer wheels gain load during cornering
        weight_transfer_lat = (self.params.mass * lateral_accel * 
                              self.params.cg_height / self.params.track_width_front)
        
        # Apply weight transfer
        normal_forces = self.static_normal_forces.copy()
        
        if longitudinal_accel > 0:  # Acceleration
            normal_forces[2:4] += weight_transfer_long / 2  # Rear gains
            normal_forces[0:2] -= weight_transfer_long / 2  # Front loses
        else:  # Braking
            normal_forces[0:2] += abs(weight_transfer_long) / 2  # Front gains
            normal_forces[2:4] -= abs(weight_transfer_long) / 2  # Rear loses
            
        if lateral_accel > 0:  # Left turn
            normal_forces[1] += abs(weight_transfer_lat) / 2  # FR gains
            normal_forces[3] += abs(weight_transfer_lat) / 2  # RR gains
            normal_forces[0] -= abs(weight_transfer_lat) / 2  # FL loses
            normal_forces[2] -= abs(weight_transfer_lat) / 2  # RL loses
        elif lateral_accel < 0:  # Right turn
            normal_forces[0] += abs(weight_transfer_lat) / 2  # FL gains
            normal_forces[2] += abs(weight_transfer_lat) / 2  # RL gains
            normal_forces[1] -= abs(weight_transfer_lat) / 2  # FR loses
            normal_forces[3] -= abs(weight_transfer_lat) / 2  # RR loses
        
        # Ensure positive normal forces
        normal_forces = np.maximum(normal_forces, 100.0)
        
        # Total suspension force (spring + damper)
        suspension_forces = F_spring + F_damper
        
        return suspension_forces, normal_forces
    
    def update_dynamics(self, suspension_z: np.ndarray, suspension_z_dot: np.ndarray,
                       vertical_velocities: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Update suspension state using simple Euler integration.
        
        Args:
            suspension_z: Current suspension compression
            suspension_z_dot: Current compression rate
            vertical_velocities: Vertical velocity at each wheel (from road)
            dt: Time step
            
        Returns:
            Updated (suspension_z, suspension_z_dot)
        """
        # Update compression (relative velocity across suspension)
        z_dot_new = vertical_velocities
        
        # Update position
        z_new = suspension_z + suspension_z_dot * dt
        
        # Limit suspension travel
        z_new = np.clip(z_new, -self.params.suspension_travel_max, 
                        self.params.suspension_travel_max)
        
        return z_new, z_dot_new


class EgoVehicle:
    """
    Ego vehicle dynamics model.
    
    Integrates all physics subsystems: tire model, suspension, steering geometry,
    and force calculations to simulate realistic vehicle behavior.
    """
    
    # Wheel indices
    FL = 0  # Front Left
    FR = 1  # Front Right
    RL = 2  # Rear Left
    RR = 3  # Rear Right
    
    def __init__(self, params: Optional[VehicleParameters] = None):
        """
        Initialize ego vehicle.
        
        Args:
            params: Vehicle parameters (uses defaults if None)
        """
        self.params = params or VehicleParameters()
        
        # Initialize subsystems
        self.tire_model = TireModel(self.params)
        self.ackermann = AckermannGeometry(self.params)
        self.suspension = SuspensionModel(self.params)
        
        # Vehicle state
        self.state = VehicleState()
        
        # Control inputs
        self.steering_input = 0.0  # steering wheel angle
        self.throttle = 0.0        # 0-1
        self.brake = 0.0           # 0-1
        
        # Cached values
        self._wheel_steer_angles = np.zeros(4)
        self._normal_forces = self.suspension.static_normal_forces.copy()
        
    def apply_control(self, steering: float, throttle: float, brake: float) -> None:
        """
        Apply control inputs to the vehicle.
        
        Args:
            steering: Steering wheel angle in radians (-max to +max)
            throttle: Throttle input 0.0 to 1.0
            brake: Brake input 0.0 to 1.0
        """
        self.steering_input = np.clip(steering, 
                                      -self.params.max_steering_angle * self.params.steering_ratio,
                                      self.params.max_steering_angle * self.params.steering_ratio)
        self.throttle = np.clip(throttle, 0.0, 1.0)
        self.brake = np.clip(brake, 0.0, 1.0)
        
        # Update wheel steering angles
        self._wheel_steer_angles = self.ackermann.get_wheel_steer_angles(self.steering_input)
        
    def _calculate_longitudinal_forces(self, road_friction: float) -> np.ndarray:
        """
        Calculate longitudinal forces at each wheel.
        
        Args:
            road_friction: Road friction coefficient (0-1)
            
        Returns:
            Array of longitudinal forces [FL, FR, RL, RR] in Newtons
        """
        forces = np.zeros(4)
        
        # Engine/driving forces
        if self.throttle > 0:
            total_drive_force = self.throttle * self.params.max_engine_force
            
            if self.params.drive_type == DriveType.FWD:
                forces[0:2] = total_drive_force / 2
            elif self.params.drive_type == DriveType.RWD:
                forces[2:4] = total_drive_force / 2
            else:  # AWD
                forces = total_drive_force / 4
        
        # Braking forces
        if self.brake > 0:
            total_brake_force = self.brake * self.params.max_brake_force
            # Distribute based on typical brake bias (60% front, 40% rear)
            forces[0:2] -= total_brake_force * 0.6 / 2
            forces[2:4] -= total_brake_force * 0.4 / 2
        
        # Rolling resistance
        v_total = np.sqrt(self.state.vx**2 + self.state.vy**2)
        if v_total > 0.1:
            F_roll = self.params.rolling_resistance_coeff * self.params.mass * 9.81
            # Distribute to all wheels
            for i in range(4):
                slip_ratio = self.tire_model.calculate_slip_ratio(
                    self.state.vx, self.state.wheel_speeds[i], self.params.wheel_radius)
                forces[i] += self.tire_model.calculate_longitudinal_force(
                    slip_ratio, self._normal_forces[i], road_friction)
        
        # Aerodynamic drag
        v_sq = self.state.vx * abs(self.state.vx)
        F_drag = 0.5 * self.params.air_density * self.params.drag_coefficient * \
                 self.params.frontal_area * v_sq
        
        # Distribute drag to all wheels proportionally
        drag_per_wheel = F_drag / 4
        forces -= drag_per_wheel
        
        return forces
    
    def _calculate_lateral_forces(self, road_friction: float) -> np.ndarray:
        """
        Calculate lateral forces at each wheel using simplified bicycle model.
        
        Args:
            road_friction: Road friction coefficient
            
        Returns:
            Array of lateral forces [FL, FR, RL, RR] in Newtons
        """
        forces = np.zeros(4)
        
        # Simplified bicycle model for stability
        # Calculate average slip angles for front and rear axles
        vx = max(abs(self.state.vx), 0.1)  # Avoid division by zero
        
        # Front axle slip angle (includes steering)
        vy_front = self.state.vy + self.state.omega * self.params.cg_to_front_axle
        slip_angle_front = np.arctan2(vy_front, vx) - self.state.steering_angle
        
        # Rear axle slip angle
        vy_rear = self.state.vy - self.state.omega * self.params.cg_to_rear_axle
        slip_angle_rear = np.arctan2(vy_rear, vx)
        
        # Calculate axle forces using linear tire model (more stable)
        # Cornering stiffness (simplified)
        C_front = 80000.0  # N/rad
        C_rear = 60000.0   # N/rad (lower for understeer)
        
        Fy_front_total = -C_front * slip_angle_front
        Fy_rear_total = -C_rear * slip_angle_rear
        
        # Distribute to individual wheels
        forces[0] = Fy_front_total / 2  # FL
        forces[1] = Fy_front_total / 2  # FR
        forces[2] = Fy_rear_total / 2   # RL
        forces[3] = Fy_rear_total / 2   # RR
        
        # Limit forces
        for i in range(4):
            Fy_max = self._normal_forces[i] * road_friction
            forces[i] = np.clip(forces[i], -Fy_max, Fy_max)
        
        return forces
    
    def _calculate_derivatives(self, state_array: np.ndarray, road_friction: float) -> np.ndarray:
        """
        Calculate state derivatives for RK4 integration.
        
        Args:
            state_array: State vector [x, y, theta, vx, vy, omega, roll, roll_rate, pitch, pitch_rate, ...]
            road_friction: Road friction coefficient
            
        Returns:
            State derivative vector
        """
        # Unpack state
        x, y, theta = state_array[0:3]
        vx, vy, omega = state_array[3:6]
        roll, roll_rate = state_array[6:8]
        pitch, pitch_rate = state_array[8:10]
        wheel_speeds = state_array[10:14]
        steering_angle = state_array[14]
        suspension_z = state_array[15:19]
        suspension_z_dot = state_array[19:23]
        
        # Calculate accelerations
        # Longitudinal and lateral forces
        Fx_wheels = self._calculate_longitudinal_forces(road_friction)
        Fy_wheels = self._calculate_lateral_forces(road_friction)
        
        # Transform wheel forces to vehicle frame
        Fx_total = 0.0
        Fy_total = 0.0
        Mz_total = 0.0  # Yaw moment
        
        for i in range(4):
            steer = self._wheel_steer_angles[i]
            Fx_total += Fx_wheels[i] * np.cos(steer) - Fy_wheels[i] * np.sin(steer)
            Fy_total += Fx_wheels[i] * np.sin(steer) + Fy_wheels[i] * np.cos(steer)
            
            # Calculate moment arm relative to CG
            if i < 2:  # Front wheels
                x_arm = self.params.cg_to_front_axle
            else:  # Rear wheels
                x_arm = -self.params.cg_to_rear_axle
                
            if i % 2 == 0:  # Left wheels
                y_arm = self.params.track_width_front / 2
            else:  # Right wheels
                y_arm = -self.params.track_width_front / 2
            
            # Yaw moment: Fy * x_arm - Fx * y_arm (force × moment arm)
            # Lateral force creates yaw moment through longitudinal arm
            Mz_total += Fy_wheels[i] * x_arm
            # Longitudinal force creates yaw moment through lateral arm
            Mz_total -= Fx_wheels[i] * y_arm
        
        # Accelerations in vehicle frame (clamped for stability)
        ax = np.clip(Fx_total / self.params.mass, -10.0, 10.0)
        ay = np.clip(Fy_total / self.params.mass, -10.0, 10.0)
        
        # Total velocity for damping calculations
        v_total = np.sqrt(vx**2 + vy**2)
        
        # Transform to global frame for position update
        ax_global = ax * np.cos(theta) - ay * np.sin(theta)
        ay_global = ax * np.sin(theta) + ay * np.cos(theta)
        
        # Velocity in global frame
        vx_global = vx * np.cos(theta) - vy * np.sin(theta)
        vy_global = vx * np.sin(theta) + vy * np.cos(theta)
        
        # Yaw acceleration with damping for stability
        # Simplified: use linear damping proportional to yaw rate
        yaw_damping = -50.0 * omega  # Linear damping
        omega_dot = (Mz_total + yaw_damping) / self.params.moment_of_inertia_z
        
        # Limit yaw acceleration for numerical stability
        omega_dot = np.clip(omega_dot, -5.0, 5.0)
        
        # Wheel speed derivatives (simplified)
        wheel_speeds_dot = np.zeros(4)
        for i in range(4):
            torque = Fx_wheels[i] * self.params.wheel_radius
            wheel_speeds_dot[i] = torque / self.params.wheel_inertia
        
        # Suspension dynamics
        vertical_vel = np.zeros(4)  # Assume flat road for now
        suspension_z_new, suspension_z_dot_new = self.suspension.update_dynamics(
            suspension_z, suspension_z_dot, vertical_vel, 0.0)  # dt=0 for derivative calc
        
        # Roll and pitch dynamics (simplified)
        # Roll from lateral acceleration
        roll_accel = (ay * self.params.cg_height - 
                     self.params.spring_stiffness_front * roll * self.params.track_width_front**2 / 4) / \
                     self.params.moment_of_inertia_x
        
        # Pitch from longitudinal acceleration
        pitch_accel = (ax * self.params.cg_height - 
                      self.params.spring_stiffness_rear * pitch * self.params.wheelbase**2 / 4) / \
                      self.params.moment_of_inertia_y
        
        # Assemble derivative vector
        derivatives = np.zeros_like(state_array)
        derivatives[0] = vx_global  # dx/dt
        derivatives[1] = vy_global  # dy/dt
        derivatives[2] = omega      # dtheta/dt
        derivatives[3] = ax         # dvx/dt
        derivatives[4] = ay         # dvy/dt
        derivatives[5] = omega_dot  # domega/dt
        derivatives[6] = roll_rate
        derivatives[7] = roll_accel
        derivatives[8] = pitch_rate
        derivatives[9] = pitch_accel
        derivatives[10:14] = wheel_speeds_dot
        derivatives[14] = (self.steering_input / self.params.steering_ratio - steering_angle) * 10.0  # Steering dynamics
        derivatives[15:19] = suspension_z_dot_new
        derivatives[19:23] = (suspension_z_new - suspension_z) / 0.01  # Approximate
        
        return derivatives
    
    def step(self, dt: float, road_friction: float = 1.0) -> Dict:
        """
        Advance simulation by one time step using RK4 integration.
        
        Args:
            dt: Time step in seconds
            road_friction: Road friction coefficient (0-1, default 1.0 for dry asphalt)
            
        Returns:
            Current vehicle state as dictionary
        """
        # Pack state into array
        state_array = np.array([
            self.state.x, self.state.y, self.state.theta,
            self.state.vx, self.state.vy, self.state.omega,
            self.state.roll, self.state.roll_rate,
            self.state.pitch, self.state.pitch_rate,
            *self.state.wheel_speeds,
            self.state.steering_angle,
            *self.state.suspension_z,
            *self.state.suspension_z_dot
        ])
        
        # RK4 integration
        k1 = self._calculate_derivatives(state_array, road_friction)
        k2 = self._calculate_derivatives(state_array + 0.5 * dt * k1, road_friction)
        k3 = self._calculate_derivatives(state_array + 0.5 * dt * k2, road_friction)
        k4 = self._calculate_derivatives(state_array + dt * k3, road_friction)
        
        # Update state
        new_state = state_array + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        # Unpack and update internal state
        self.state = VehicleState(
            x=new_state[0],
            y=new_state[1],
            theta=new_state[2],
            vx=new_state[3],
            vy=new_state[4],
            omega=new_state[5],
            roll=new_state[6],
            roll_rate=new_state[7],
            pitch=new_state[8],
            pitch_rate=new_state[9],
            wheel_speeds=new_state[10:14],
            steering_angle=new_state[14],
            suspension_z=new_state[15:19],
            suspension_z_dot=new_state[19:23]
        )
        
        # Update suspension normal forces
        _, self._normal_forces = self.suspension.calculate_forces(
            self.state.suspension_z, self.state.suspension_z_dot,
            self.state.vx - (self.state.vx if abs(self.state.vx) < 0.1 else 0),  # Long accel approximation
            self.state.vy * self.state.omega  # Lateral accel approximation
        )
        
        return self.get_state()
    
    def get_state(self) -> Dict:
        """
        Get current vehicle state as dictionary.
        
        Returns:
            Dictionary containing all vehicle state variables
        """
        v_total = np.sqrt(self.state.vx**2 + self.state.vy**2)
        
        return {
            # Position
            'x': float(self.state.x),
            'y': float(self.state.y),
            'theta': float(self.state.theta),
            'heading_deg': float(np.degrees(self.state.theta)),
            
            # Velocity
            'vx': float(self.state.vx),
            'vy': float(self.state.vy),
            'v_total': float(v_total),
            'v_kmh': float(v_total * 3.6),
            
            # Acceleration (approximate from state change)
            'omega': float(self.state.omega),
            'omega_deg_s': float(np.degrees(self.state.omega)),
            
            # Attitude
            'roll': float(self.state.roll),
            'roll_deg': float(np.degrees(self.state.roll)),
            'pitch': float(self.state.pitch),
            'pitch_deg': float(np.degrees(self.state.pitch)),
            
            # Steering
            'steering_angle': float(self.state.steering_angle),
            'steering_deg': float(np.degrees(self.state.steering_angle)),
            'steering_input': float(self.steering_input),
            
            # Wheels
            'wheel_speeds': self.state.wheel_speeds.tolist(),
            'wheel_steer_angles': self._wheel_steer_angles.tolist(),
            
            # Suspension
            'suspension_z': self.state.suspension_z.tolist(),
            'normal_forces': self._normal_forces.tolist(),
            
            # Control
            'throttle': float(self.throttle),
            'brake': float(self.brake)
        }
    
    def reset(self, position: Tuple[float, float] = (0.0, 0.0), 
              heading: float = 0.0) -> None:
        """
        Reset vehicle to initial state.
        
        Args:
            position: (x, y) position in meters
            heading: Heading angle in radians
        """
        self.state = VehicleState(
            x=position[0],
            y=position[1],
            theta=heading
        )
        
        self.steering_input = 0.0
        self.throttle = 0.0
        self.brake = 0.0
        
        self._wheel_steer_angles = np.zeros(4)
        self._normal_forces = self.suspension.static_normal_forces.copy()


class PhysicsEngine:
    """
    SYNAPSCAPE Physics Engine - "Mapping the Neural Road"
    
    Main interface for vehicle dynamics simulation. Manages the ego vehicle
    and provides high-level control and state access.
    """
    
    def __init__(self, vehicle_params: Optional[VehicleParameters] = None):
        """
        Initialize the physics engine.
        
        Args:
            vehicle_params: Vehicle parameters (uses defaults if None)
        """
        self.vehicle = EgoVehicle(vehicle_params)
        self.simulation_time = 0.0
        self.step_count = 0
        
        # Simulation settings
        self.target_dt = 1.0 / 60.0  # 60 Hz default
        
    def apply_control(self, steering: float, throttle: float, brake: float) -> None:
        """
        Apply control inputs to the ego vehicle.
        
        Args:
            steering: Steering wheel angle in radians (-max to +max)
            throttle: Throttle input 0.0 to 1.0
            brake: Brake input 0.0 to 1.0
        """
        self.vehicle.apply_control(steering, throttle, brake)
        
    def step(self, dt: Optional[float] = None, road_friction: float = 1.0) -> Dict:
        """
        Advance simulation by one time step.
        
        Args:
            dt: Time step in seconds (uses default 1/60s if None)
            road_friction: Road friction coefficient (0-1)
            
        Returns:
            Current vehicle state dictionary
        """
        if dt is None:
            dt = self.target_dt
            
        state = self.vehicle.step(dt, road_friction)
        
        self.simulation_time += dt
        self.step_count += 1
        
        # Add simulation metadata
        state['simulation_time'] = self.simulation_time
        state['step_count'] = self.step_count
        
        return state
    
    def get_state(self) -> Dict:
        """
        Get current vehicle state.
        
        Returns:
            Vehicle state dictionary
        """
        state = self.vehicle.get_state()
        state['simulation_time'] = self.simulation_time
        state['step_count'] = self.step_count
        return state
    
    def reset(self, position: Tuple[float, float] = (0.0, 0.0),
              heading: float = 0.0) -> Dict:
        """
        Reset simulation to initial state.
        
        Args:
            position: (x, y) initial position
            heading: Initial heading in radians
            
        Returns:
            Initial vehicle state
        """
        self.vehicle.reset(position, heading)
        self.simulation_time = 0.0
        self.step_count = 0
        return self.get_state()
    
    def run_simulation(self, duration: float, control_func, 
                       road_friction: float = 1.0) -> list:
        """
        Run simulation for specified duration with given control function.
        
        Args:
            duration: Simulation duration in seconds
            control_func: Function that returns (steering, throttle, brake) given time
            road_friction: Road friction coefficient
            
        Returns:
            List of state dictionaries at each time step
        """
        states = []
        num_steps = int(duration / self.target_dt)
        
        for i in range(num_steps):
            t = i * self.target_dt
            steering, throttle, brake = control_func(t)
            self.apply_control(steering, throttle, brake)
            state = self.step(self.target_dt, road_friction)
            states.append(state)
            
        return states


# Convenience functions for common scenarios
def create_sedan_params() -> VehicleParameters:
    """Create parameters for a typical sedan."""
    return VehicleParameters(
        mass=1500.0,
        wheelbase=2.7,
        track_width_front=1.55,
        track_width_rear=1.55,
        cg_height=0.5,
        drive_type=DriveType.RWD
    )


def create_suv_params() -> VehicleParameters:
    """Create parameters for a typical SUV."""
    return VehicleParameters(
        mass=2200.0,
        wheelbase=2.9,
        track_width_front=1.65,
        track_width_rear=1.65,
        cg_height=0.7,
        drive_type=DriveType.AWD,
        drag_coefficient=0.35,
        frontal_area=2.8
    )


def create_sports_car_params() -> VehicleParameters:
    """Create parameters for a sports car."""
    return VehicleParameters(
        mass=1300.0,
        wheelbase=2.5,
        track_width_front=1.6,
        track_width_rear=1.65,
        cg_height=0.4,
        drive_type=DriveType.RWD,
        drag_coefficient=0.28,
        frontal_area=2.0,
        max_engine_force=12000.0,
        max_brake_force=20000.0,
        tire_b=12.0,
        tire_d=1.1
    )


if __name__ == "__main__":
    # Demo/test code
    print("SYNAPSCAPE Physics Engine - 'Mapping the Neural Road'")
    print("=" * 60)
    
    # Create physics engine with sedan parameters
    params = create_sedan_params()
    engine = PhysicsEngine(params)
    
    # Simple lane change maneuver test
    def control_func(t):
        if t < 2.0:
            return 0.0, 0.5, 0.0    # Straight acceleration
        elif t < 3.0:
            return 0.1, 0.3, 0.0    # Begin lane change
        elif t < 4.0:
            return -0.1, 0.3, 0.0   # Complete lane change
        elif t < 6.0:
            return 0.0, 0.4, 0.0    # Straight driving
        elif t < 7.0:
            return 0.0, 0.0, 0.5    # Brake
        else:
            return 0.0, 0.0, 0.0    # Coast to stop
    
    print("\nRunning 10-second simulation...")
    states = engine.run_simulation(10.0, control_func)
    
    # Print some key states
    print("\nSimulation Results:")
    print("-" * 60)
    for i in [0, 60, 120, 180, 240, 300, 360, 420, 480, 540, 599]:
        if i < len(states):
            s = states[i]
            print(f"t={s['simulation_time']:.2f}s: "
                  f"pos=({s['x']:.2f}, {s['y']:.2f}), "
                  f"v={s['v_kmh']:.1f} km/h, "
                  f"heading={s['heading_deg']:.1f}°")
    
    print("\n" + "=" * 60)
    print("Physics Engine Demo Complete!")
