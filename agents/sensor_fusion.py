"""
SYNAPSCAPE SensorFusion Agent - "Mapping the Neural Road"

This module implements a comprehensive multi-sensor perception system for autonomous
driving simulation. It fuses data from 8 virtual cameras, 32-beam LiDAR, radar,
IMU, and GPS to create a unified Bird's Eye View (BEV) representation.

Author: SYNAPSCAPE Team
Version: 1.0.0
Python: 3.11+
Dependencies: numpy, torch, pygame
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    import pygame


# =============================================================================
# Type Aliases
# =============================================================================

ArrayF32 = npt.NDArray[np.float32]
ArrayU8 = npt.NDArray[np.uint8]
CameraFeed = ArrayU8  # (H, W, 3) RGB image
LidarPoints = ArrayF32  # (N, 4) array of [x, y, z, intensity]
RadarDetection = Tuple[float, float, float]  # (range, angle, velocity)
IMUReading = Tuple[ArrayF32, ArrayF32]  # (acceleration, gyroscope)
BEVTensor = torch.Tensor  # (C, H, W) PyTorch tensor


# =============================================================================
# Enums and Constants
# =============================================================================

class CameraID(Enum):
    """Identifier for each of the 8 virtual cameras."""
    FRONT_NARROW = 0
    FRONT_WIDE = 1
    FRONT_LEFT = 2
    FRONT_RIGHT = 3
    REAR_LEFT = 4
    REAR_RIGHT = 5
    REAR = 6
    BACKUP = 7


class ObjectClass(Enum):
    """Classification of detected objects."""
    UNKNOWN = 0
    VEHICLE = 1
    PEDESTRIAN = 2
    CYCLIST = 3
    TRAFFIC_LIGHT = 4
    TRAFFIC_SIGN = 5
    LANE_MARKING = 6
    DRIVABLE_AREA = 7


# Camera specifications
CAMERA_SPECS: Dict[CameraID, Dict[str, Any]] = {
    CameraID.FRONT_NARROW: {
        "fov": 30.0,  # degrees
        "range": 200.0,  # meters
        "resolution": (1280, 720),
        "mount_angle": 0.0,  # degrees from forward
        "mount_height": 1.5,  # meters
        "description": "Long range detection"
    },
    CameraID.FRONT_WIDE: {
        "fov": 120.0,
        "range": 50.0,
        "resolution": (1280, 720),
        "mount_angle": 0.0,
        "mount_height": 1.5,
        "description": "Intersection and turns"
    },
    CameraID.FRONT_LEFT: {
        "fov": 90.0,
        "range": 100.0,
        "resolution": (1280, 720),
        "mount_angle": -45.0,
        "mount_height": 1.2,
        "description": "Lane changes"
    },
    CameraID.FRONT_RIGHT: {
        "fov": 90.0,
        "range": 100.0,
        "resolution": (1280, 720),
        "mount_angle": 45.0,
        "mount_height": 1.2,
        "description": "Lane changes"
    },
    CameraID.REAR_LEFT: {
        "fov": 90.0,
        "range": 80.0,
        "resolution": (1280, 720),
        "mount_angle": -135.0,
        "mount_height": 1.2,
        "description": "Blind spot detection"
    },
    CameraID.REAR_RIGHT: {
        "fov": 90.0,
        "range": 80.0,
        "resolution": (1280, 720),
        "mount_angle": 135.0,
        "mount_height": 1.2,
        "description": "Blind spot detection"
    },
    CameraID.REAR: {
        "fov": 100.0,
        "range": 150.0,
        "resolution": (1280, 720),
        "mount_angle": 180.0,
        "mount_height": 1.5,
        "description": "Following vehicles"
    },
    CameraID.BACKUP: {
        "fov": 140.0,
        "range": 30.0,
        "resolution": (1280, 720),
        "mount_angle": 180.0,
        "mount_height": 0.8,
        "description": "Parking assistance"
    }
}

# LiDAR specifications
LIDAR_SPECS = {
    "num_beams": 32,
    "horizontal_fov": 360.0,
    "vertical_fov": (-15.0, 15.0),
    "range": 200.0,
    "update_rate": 10.0,  # Hz
    "horizontal_resolution": 0.2,  # degrees per point
    "noise_std": 0.02,  # meters
}

# Radar specifications
RADAR_SPECS = {
    "front": {
        "range": 200.0,
        "fov": 30.0,
        "range_resolution": 0.5,
        "velocity_resolution": 0.1,
        "mount_angle": 0.0,
    },
    "rear": {
        "range": 80.0,
        "fov": 90.0,
        "range_resolution": 0.3,
        "velocity_resolution": 0.15,
        "mount_angle": 180.0,
    }
}

# IMU specifications
IMU_SPECS = {
    "accel_noise_std": 0.05,  # m/s^2
    "gyro_noise_std": 0.005,  # rad/s
    "accel_bias_std": 0.01,
    "gyro_bias_std": 0.001,
    "update_rate": 100.0,  # Hz
}

# GPS specifications
GPS_SPECS = {
    "position_accuracy": 2.0,  # meters (1-3m typical)
    "velocity_accuracy": 0.1,  # m/s
    "update_rate": 10.0,  # Hz
}

# BEV specifications
BEV_SPECS = {
    "grid_size": (200.0, 200.0),  # meters (width, height)
    "resolution": (256, 256),  # pixels
    "layers": 6,  # number of channels
    "ego_position": (128, 200),  # ego at bottom center
}


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class VehicleState:
    """Represents the current state of the ego vehicle."""
    position: ArrayF32 = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    velocity: ArrayF32 = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    acceleration: ArrayF32 = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    orientation: ArrayF32 = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    angular_velocity: ArrayF32 = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    timestamp: float = 0.0

    def __post_init__(self):
        """Ensure all arrays are float32."""
        self.position = np.asarray(self.position, dtype=np.float32)
        self.velocity = np.asarray(self.velocity, dtype=np.float32)
        self.acceleration = np.asarray(self.acceleration, dtype=np.float32)
        self.orientation = np.asarray(self.orientation, dtype=np.float32)
        self.angular_velocity = np.asarray(self.angular_velocity, dtype=np.float32)


@dataclass
class WorldObject:
    """Represents an object in the world (vehicle, pedestrian, etc.)."""
    object_id: int
    object_class: ObjectClass
    position: ArrayF32
    velocity: ArrayF32
    dimensions: ArrayF32  # (length, width, height)
    orientation: float = 0.0
    confidence: float = 1.0

    def __post_init__(self):
        """Ensure all arrays are float32."""
        self.position = np.asarray(self.position, dtype=np.float32)
        self.velocity = np.asarray(self.velocity, dtype=np.float32)
        self.dimensions = np.asarray(self.dimensions, dtype=np.float32)


@dataclass
class CameraData:
    """Stores processed camera data."""
    rgb_image: CameraFeed
    depth_map: Optional[ArrayF32] = None
    segmentation_mask: Optional[ArrayU8] = None
    timestamp: float = 0.0


@dataclass
class LiDARData:
    """Stores processed LiDAR point cloud."""
    points: LidarPoints  # (N, 4) - [x, y, z, intensity]
    ground_mask: ArrayF32  # (N,) - 1 for ground, 0 for non-ground
    timestamp: float = 0.0


@dataclass
class RadarData:
    """Stores processed radar detections."""
    detections: List[RadarDetection]
    timestamp: float = 0.0


@dataclass
class IMUData:
    """Stores IMU readings."""
    acceleration: ArrayF32  # (3,) - m/s^2
    gyroscope: ArrayF32  # (3,) - rad/s
    timestamp: float = 0.0


@dataclass
class GPSData:
    """Stores GPS readings."""
    position: ArrayF32  # (3,) - x, y, z in meters
    velocity: ArrayF32  # (3,) - m/s
    timestamp: float = 0.0


# =============================================================================
# SensorFusion Class
# =============================================================================

class SensorFusion:
    """
    Multi-sensor perception system for autonomous driving simulation.
    
    SYNAPSCAPE SensorFusion implements a comprehensive perception stack that
    processes data from 8 virtual cameras, 32-beam LiDAR, radar, IMU, and GPS
    to create a unified Bird's Eye View (BEV) representation of the environment.
    
    Attributes:
        num_cameras: Number of virtual cameras (8)
        lidar_beams: Number of LiDAR beams (32)
        bev_shape: Shape of BEV tensor (C, H, W)
        device: PyTorch device for tensor operations
    
    Example:
        >>> fusion = SensorFusion(device='cuda')
        >>> fusion.update(vehicle_state, world_objects)
        >>> bev = fusion.get_bev_tensor()
        >>> camera_feed = fusion.get_camera_feed(CameraID.FRONT_NARROW)
    """

    def __init__(
        self,
        device: Union[str, torch.device] = 'cpu',
        seed: Optional[int] = None,
        enable_noise: bool = True
    ) -> None:
        """
        Initialize the SensorFusion system.
        
        Args:
            device: PyTorch device for tensor operations ('cpu' or 'cuda')
            seed: Random seed for reproducible noise
            enable_noise: Whether to add realistic sensor noise
        """
        self.device = torch.device(device)
        self.enable_noise = enable_noise
        
        # Set random seed if provided
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)
        
        # Initialize camera data storage
        self._camera_data: Dict[CameraID, CameraData] = {}
        self._init_cameras()
        
        # Initialize LiDAR data storage
        self._lidar_data: Optional[LiDARData] = None
        
        # Initialize radar data storage
        self._radar_data: Optional[RadarData] = None
        
        # Initialize IMU data storage
        self._imu_data: Optional[IMUData] = None
        self._imu_bias_accel = np.zeros(3, dtype=np.float32)
        self._imu_bias_gyro = np.zeros(3, dtype=np.float32)
        
        # Initialize GPS data storage
        self._gps_data: Optional[GPSData] = None
        
        # Initialize BEV tensor
        self._bev_tensor: Optional[BEVTensor] = None
        self._bev_shape = (BEV_SPECS["layers"], BEV_SPECS["resolution"][1], BEV_SPECS["resolution"][0])
        
        # Vehicle state cache
        self._vehicle_state: Optional[VehicleState] = None
        self._world_objects: List[WorldObject] = []
        self._timestamp: float = 0.0
        
        # Precompute LiDAR beam angles
        self._lidar_beam_angles = self._compute_lidar_beam_angles()
        
        # Debug visualization cache
        self._debug_surface: Optional[Any] = None
        
    def _init_cameras(self) -> None:
        """Initialize camera data structures."""
        for cam_id in CameraID:
            specs = CAMERA_SPECS[cam_id]
            h, w = specs["resolution"][1], specs["resolution"][0]
            
            # Initialize with blank images
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            depth = np.zeros((h, w), dtype=np.float32)
            seg = np.zeros((h, w), dtype=np.uint8)
            
            self._camera_data[cam_id] = CameraData(
                rgb_image=rgb,
                depth_map=depth,
                segmentation_mask=seg,
                timestamp=0.0
            )
    
    def _compute_lidar_beam_angles(self) -> ArrayF32:
        """
        Compute vertical angles for each LiDAR beam.
        
        Returns:
            Array of beam angles in radians
        """
        v_fov_min, v_fov_max = LIDAR_SPECS["vertical_fov"]
        num_beams = LIDAR_SPECS["num_beams"]
        
        # Linearly spaced angles
        angles = np.linspace(v_fov_min, v_fov_max, num_beams, dtype=np.float32)
        return np.deg2rad(angles)
    
    def update(
        self,
        vehicle_state: VehicleState,
        world_objects: List[WorldObject],
        timestamp: Optional[float] = None
    ) -> None:
        """
        Update all sensors with new vehicle state and world objects.
        
        This is the main entry point for sensor processing. It generates
        synthetic sensor readings based on the current vehicle state and
        world objects, then fuses them into a unified BEV representation.
        
        Args:
            vehicle_state: Current state of the ego vehicle
            world_objects: List of objects in the world
            timestamp: Current simulation time (auto-generated if None)
        """
        self._vehicle_state = vehicle_state
        self._world_objects = world_objects
        self._timestamp = timestamp if timestamp is not None else self._timestamp + 0.1
        
        # Update all sensors
        self._update_cameras()
        self._update_lidar()
        self._update_radar()
        self._update_imu()
        self._update_gps()
        
        # Fuse into BEV
        self._update_bev()
    
    def _update_cameras(self) -> None:
        """Generate synthetic camera images based on world objects."""
        if self._vehicle_state is None:
            return
        
        ego_pos = self._vehicle_state.position
        ego_yaw = self._vehicle_state.orientation[2]  # Assuming z-axis rotation
        
        for cam_id in CameraID:
            specs = CAMERA_SPECS[cam_id]
            h, w = specs["resolution"][1], specs["resolution"][0]
            
            # Initialize blank image
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            depth = np.ones((h, w), dtype=np.float32) * specs["range"]
            
            # Camera parameters
            cam_fov = np.deg2rad(specs["fov"])
            cam_range = specs["range"]
            cam_angle = np.deg2rad(specs["mount_angle"] + ego_yaw)
            cam_height = specs["mount_height"]
            
            # Generate sky gradient
            for y in range(h // 2):
                intensity = int(135 + 120 * (y / (h // 2)))
                rgb[y, :] = [intensity, intensity, min(255, int(intensity * 1.1))]
            
            # Generate ground
            for y in range(h // 2, h):
                intensity = int(80 - 40 * ((y - h // 2) / (h // 2)))
                rgb[y, :] = [intensity, intensity, intensity]
            
            # Render objects visible to this camera
            for obj in self._world_objects:
                # Transform object to camera frame
                dx = obj.position[0] - ego_pos[0]
                dy = obj.position[1] - ego_pos[1]
                
                # Rotate to camera frame
                rel_x = dx * np.cos(-cam_angle) - dy * np.sin(-cam_angle)
                rel_y = dx * np.sin(-cam_angle) + dy * np.cos(-cam_angle)
                
                # Check if in FOV and range
                if rel_x <= 0 or rel_x > cam_range:
                    continue
                
                angle_to_obj = np.arctan2(rel_y, rel_x)
                if abs(angle_to_obj) > cam_fov / 2:
                    continue
                
                # Project to image coordinates
                u = int(w / 2 + (angle_to_obj / (cam_fov / 2)) * (w / 2))
                v = int(h / 2 + (cam_height - obj.position[2]) / rel_x * (h / 2))
                
                # Draw object based on class
                obj_size = max(10, int(50 / rel_x))
                color = self._get_object_color(obj.object_class)
                
                if 0 <= u - obj_size // 2 < w and 0 <= u + obj_size // 2 < w:
                    if 0 <= v - obj_size // 2 < h and 0 <= v + obj_size // 2 < h:
                        rgb[v - obj_size // 2:v + obj_size // 2, 
                            u - obj_size // 2:u + obj_size // 2] = color
                        depth[v - obj_size // 2:v + obj_size // 2,
                              u - obj_size // 2:u + obj_size // 2] = rel_x
            
            # Add noise if enabled
            if self.enable_noise:
                noise = np.random.normal(0, 2, rgb.shape).astype(np.int16)
                rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            self._camera_data[cam_id] = CameraData(
                rgb_image=rgb,
                depth_map=depth,
                timestamp=self._timestamp
            )
    
    def _get_object_color(self, obj_class: ObjectClass) -> List[int]:
        """Get RGB color for object class."""
        colors = {
            ObjectClass.VEHICLE: [200, 50, 50],
            ObjectClass.PEDESTRIAN: [50, 200, 50],
            ObjectClass.CYCLIST: [50, 50, 200],
            ObjectClass.TRAFFIC_LIGHT: [200, 200, 50],
            ObjectClass.TRAFFIC_SIGN: [200, 100, 50],
            ObjectClass.LANE_MARKING: [200, 200, 200],
            ObjectClass.DRIVABLE_AREA: [100, 100, 100],
            ObjectClass.UNKNOWN: [150, 150, 150],
        }
        return colors.get(obj_class, [150, 150, 150])
    
    def _update_lidar(self) -> None:
        """Generate synthetic LiDAR point cloud."""
        if self._vehicle_state is None:
            return
        
        ego_pos = self._vehicle_state.position
        ego_yaw = self._vehicle_state.orientation[2]
        
        points_list = []
        ground_mask_list = []
        
        num_horizontal = int(LIDAR_SPECS["horizontal_fov"] / LIDAR_SPECS["horizontal_resolution"])
        horizontal_angles = np.deg2rad(np.linspace(0, 360, num_horizontal, endpoint=False))
        
        # Generate points for each beam
        for beam_angle in self._lidar_beam_angles:
            for h_angle in horizontal_angles:
                # Ray direction in world frame
                ray_x = np.cos(beam_angle) * np.cos(h_angle + ego_yaw)
                ray_y = np.cos(beam_angle) * np.sin(h_angle + ego_yaw)
                ray_z = np.sin(beam_angle)
                
                # Check intersection with objects
                min_dist = LIDAR_SPECS["range"]
                hit_ground = False
                
                for obj in self._world_objects:
                    # Simple bounding box intersection
                    dx = obj.position[0] - ego_pos[0]
                    dy = obj.position[1] - ego_pos[1]
                    dz = obj.position[2] - ego_pos[2]
                    
                    # Project onto ray
                    dot = dx * ray_x + dy * ray_y + dz * ray_z
                    if dot <= 0 or dot > min_dist:
                        continue
                    
                    # Check if within object bounds
                    perp_x = dx - dot * ray_x
                    perp_y = dy - dot * ray_y
                    perp_z = dz - dot * ray_z
                    perp_dist = np.sqrt(perp_x**2 + perp_y**2 + perp_z**2)
                    
                    max_dim = max(obj.dimensions) / 2
                    if perp_dist < max_dim:
                        min_dist = dot
                        hit_ground = obj.position[2] < 0.3  # Ground threshold
                
                # Ground plane detection
                if min_dist == LIDAR_SPECS["range"]:
                    # Ray extends to ground
                    if ray_z < 0:
                        ground_dist = -ego_pos[2] / ray_z
                        if ground_dist < LIDAR_SPECS["range"]:
                            min_dist = ground_dist
                            hit_ground = True
                
                # Add point if within range
                if min_dist < LIDAR_SPECS["range"]:
                    x = ego_pos[0] + min_dist * ray_x
                    y = ego_pos[1] + min_dist * ray_y
                    z = ego_pos[2] + min_dist * ray_z
                    
                    # Intensity based on reflectivity (simplified)
                    intensity = 0.8 if hit_ground else 0.5
                    intensity += np.random.normal(0, 0.05) if self.enable_noise else 0
                    intensity = np.clip(intensity, 0, 1)
                    
                    # Add noise
                    if self.enable_noise:
                        x += np.random.normal(0, LIDAR_SPECS["noise_std"])
                        y += np.random.normal(0, LIDAR_SPECS["noise_std"])
                        z += np.random.normal(0, LIDAR_SPECS["noise_std"])
                    
                    points_list.append([x, y, z, intensity])
                    ground_mask_list.append(1.0 if hit_ground else 0.0)
        
        if points_list:
            points = np.array(points_list, dtype=np.float32)
            ground_mask = np.array(ground_mask_list, dtype=np.float32)
        else:
            points = np.zeros((0, 4), dtype=np.float32)
            ground_mask = np.zeros(0, dtype=np.float32)
        
        self._lidar_data = LiDARData(
            points=points,
            ground_mask=ground_mask,
            timestamp=self._timestamp
        )
    
    def _update_radar(self) -> None:
        """Generate synthetic radar detections."""
        if self._vehicle_state is None:
            return
        
        ego_pos = self._vehicle_state.position
        ego_vel = self._vehicle_state.velocity
        ego_yaw = self._vehicle_state.orientation[2]
        
        detections: List[RadarDetection] = []
        
        for radar_name, specs in RADAR_SPECS.items():
            radar_range = specs["range"]
            radar_fov = np.deg2rad(specs["fov"])
            radar_angle = np.deg2rad(specs["mount_angle"] + ego_yaw)
            
            for obj in self._world_objects:
                # Transform to radar frame
                dx = obj.position[0] - ego_pos[0]
                dy = obj.position[1] - ego_pos[1]
                
                # Rotate to radar frame
                rel_x = dx * np.cos(-radar_angle) - dy * np.sin(-radar_angle)
                rel_y = dx * np.sin(-radar_angle) + dy * np.cos(-radar_angle)
                
                # Check range and FOV
                range_to_obj = np.sqrt(rel_x**2 + rel_y**2)
                if range_to_obj > radar_range or rel_x <= 0:
                    continue
                
                angle_to_obj = np.arctan2(rel_y, rel_x)
                if abs(angle_to_obj) > radar_fov / 2:
                    continue
                
                # Calculate relative velocity (Doppler)
                dvx = obj.velocity[0] - ego_vel[0]
                dvy = obj.velocity[1] - ego_vel[1]
                
                # Project onto line of sight
                los_x = dx / range_to_obj
                los_y = dy / range_to_obj
                relative_velocity = dvx * los_x + dvy * los_y
                
                # Add noise
                if self.enable_noise:
                    range_to_obj += np.random.normal(0, specs["range_resolution"])
                    angle_to_obj += np.random.normal(0, 0.01)
                    relative_velocity += np.random.normal(0, specs["velocity_resolution"])
                
                detections.append((range_to_obj, angle_to_obj, relative_velocity))
        
        self._radar_data = RadarData(
            detections=detections,
            timestamp=self._timestamp
        )
    
    def _update_imu(self) -> None:
        """Generate synthetic IMU readings."""
        if self._vehicle_state is None:
            return
        
        # Get true values
        true_accel = self._vehicle_state.acceleration.copy()
        true_gyro = self._vehicle_state.angular_velocity.copy()
        
        # Add gravity compensation (simplified)
        true_accel[2] += 9.81
        
        # Update biases (random walk)
        if self.enable_noise:
            self._imu_bias_accel += np.random.normal(0, IMU_SPECS["accel_bias_std"], 3)
            self._imu_bias_gyro += np.random.normal(0, IMU_SPECS["gyro_bias_std"], 3)
            
            # Add noise and bias
            accel = true_accel + self._imu_bias_accel + np.random.normal(0, IMU_SPECS["accel_noise_std"], 3)
            gyro = true_gyro + self._imu_bias_gyro + np.random.normal(0, IMU_SPECS["gyro_noise_std"], 3)
        else:
            accel = true_accel
            gyro = true_gyro
        
        self._imu_data = IMUData(
            acceleration=accel.astype(np.float32),
            gyroscope=gyro.astype(np.float32),
            timestamp=self._timestamp
        )
    
    def _update_gps(self) -> None:
        """Generate synthetic GPS readings."""
        if self._vehicle_state is None:
            return
        
        true_pos = self._vehicle_state.position.copy()
        true_vel = self._vehicle_state.velocity.copy()
        
        if self.enable_noise:
            # Position noise (2D)
            pos_noise = np.random.normal(0, GPS_SPECS["position_accuracy"], 2)
            true_pos[0] += pos_noise[0]
            true_pos[1] += pos_noise[1]
            
            # Velocity noise
            vel_noise = np.random.normal(0, GPS_SPECS["velocity_accuracy"], 3)
            true_vel += vel_noise
        
        self._gps_data = GPSData(
            position=true_pos.astype(np.float32),
            velocity=true_vel.astype(np.float32),
            timestamp=self._timestamp
        )
    
    def _update_bev(self) -> None:
        """Fuse all sensor data into BEV representation."""
        grid_w, grid_h = BEV_SPECS["resolution"]
        bev_range_x, bev_range_y = BEV_SPECS["grid_size"]
        
        # Initialize BEV layers
        # Layer 0: Drivable area
        # Layer 1: Lane markings
        # Layer 2: Vehicles
        # Layer 3: Pedestrians
        # Layer 4: Traffic lights/signs
        # Layer 5: Occupancy grid
        bev = np.zeros((BEV_SPECS["layers"], grid_h, grid_w), dtype=np.float32)
        
        # Ego position in BEV (bottom center)
        ego_bev_x = grid_w // 2
        ego_bev_y = grid_h - 10
        
        # Meters per pixel
        m_per_px_x = bev_range_x / grid_w
        m_per_px_y = bev_range_y / grid_h
        
        # Add LiDAR points to BEV
        if self._lidar_data is not None and len(self._lidar_data.points) > 0:
            points = self._lidar_data.points
            ground_mask = self._lidar_data.ground_mask
            
            for i, (x, y, z, intensity) in enumerate(points):
                # Transform to ego frame (simplified)
                if self._vehicle_state is not None:
                    x -= self._vehicle_state.position[0]
                    y -= self._vehicle_state.position[1]
                
                # Convert to BEV coordinates
                bev_x = int(ego_bev_x + x / m_per_px_x)
                bev_y = int(ego_bev_y - y / m_per_px_y)
                
                if 0 <= bev_x < grid_w and 0 <= bev_y < grid_h:
                    if ground_mask[i] > 0.5:
                        bev[0, bev_y, bev_x] = max(bev[0, bev_y, bev_x], intensity)
                    else:
                        bev[5, bev_y, bev_x] = max(bev[5, bev_y, bev_x], intensity)
        
        # Add world objects to BEV
        for obj in self._world_objects:
            x = obj.position[0]
            y = obj.position[1]
            
            if self._vehicle_state is not None:
                x -= self._vehicle_state.position[0]
                y -= self._vehicle_state.position[1]
            
            bev_x = int(ego_bev_x + x / m_per_px_x)
            bev_y = int(ego_bev_y - y / m_per_px_y)
            
            obj_size = max(2, int(max(obj.dimensions[:2]) / m_per_px_x))
            
            x1 = max(0, bev_x - obj_size // 2)
            x2 = min(grid_w, bev_x + obj_size // 2)
            y1 = max(0, bev_y - obj_size // 2)
            y2 = min(grid_h, bev_y + obj_size // 2)
            
            if obj.object_class == ObjectClass.VEHICLE:
                bev[2, y1:y2, x1:x2] = obj.confidence
            elif obj.object_class == ObjectClass.PEDESTRIAN:
                bev[3, y1:y2, x1:x2] = obj.confidence
            elif obj.object_class in (ObjectClass.TRAFFIC_LIGHT, ObjectClass.TRAFFIC_SIGN):
                bev[4, y1:y2, x1:x2] = obj.confidence
            elif obj.object_class == ObjectClass.LANE_MARKING:
                bev[1, y1:y2, x1:x2] = obj.confidence
        
        # Convert to PyTorch tensor
        self._bev_tensor = torch.from_numpy(bev).to(self.device)
    
    def get_camera_feed(self, camera_id: CameraID) -> CameraFeed:
        """
        Get RGB image from specified camera.
        
        Args:
            camera_id: Identifier for the camera
        
        Returns:
            RGB image as (H, W, 3) uint8 array
        
        Raises:
            KeyError: If camera_id is invalid
        """
        if camera_id not in self._camera_data:
            raise KeyError(f"Invalid camera ID: {camera_id}")
        return self._camera_data[camera_id].rgb_image.copy()
    
    def get_lidar_points(self) -> LidarPoints:
        """
        Get LiDAR point cloud.
        
        Returns:
            Point cloud as (N, 4) float32 array where each row is [x, y, z, intensity]
            Returns empty array if LiDAR data not available.
        """
        if self._lidar_data is None:
            return np.zeros((0, 4), dtype=np.float32)
        return self._lidar_data.points.copy()
    
    def get_radar_detections(self) -> List[RadarDetection]:
        """
        Get radar detections.
        
        Returns:
            List of (range, angle, velocity) tuples
            Range in meters, angle in radians, velocity in m/s
        """
        if self._radar_data is None:
            return []
        return self._radar_data.detections.copy()
    
    def get_imu_reading(self) -> IMUReading:
        """
        Get IMU sensor reading.
        
        Returns:
            Tuple of (acceleration, gyroscope) arrays
            - acceleration: (3,) float32 array in m/s^2
            - gyroscope: (3,) float32 array in rad/s
        """
        if self._imu_data is None:
            zero = np.zeros(3, dtype=np.float32)
            return (zero, zero)
        return (
            self._imu_data.acceleration.copy(),
            self._imu_data.gyroscope.copy()
        )
    
    def get_gps_reading(self) -> Tuple[ArrayF32, ArrayF32]:
        """
        Get GPS sensor reading.
        
        Returns:
            Tuple of (position, velocity) arrays
            - position: (3,) float32 array in meters
            - velocity: (3,) float32 array in m/s
        """
        if self._gps_data is None:
            zero = np.zeros(3, dtype=np.float32)
            return (zero, zero)
        return (
            self._gps_data.position.copy(),
            self._gps_data.velocity.copy()
        )
    
    def get_bev_tensor(self) -> BEVTensor:
        """
        Get Bird's Eye View fused representation.
        
        Returns:
            PyTorch tensor of shape (C, H, W) where:
            - C = 6 channels
            - H, W = 256x256 pixels
            
            Channel mapping:
            0: Drivable area
            1: Lane markings
            2: Vehicles
            3: Pedestrians
            4: Traffic lights/signs
            5: General occupancy
        """
        if self._bev_tensor is None:
            return torch.zeros(self._bev_shape, device=self.device)
        return self._bev_tensor.clone()
    
    def get_all_camera_feeds(self) -> Dict[CameraID, CameraFeed]:
        """
        Get all camera feeds at once.
        
        Returns:
            Dictionary mapping CameraID to RGB images
        """
        return {cam_id: data.rgb_image.copy() 
                for cam_id, data in self._camera_data.items()}
    
    def get_sensor_metadata(self) -> Dict[str, Any]:
        """
        Get metadata about all sensors.
        
        Returns:
            Dictionary containing sensor specifications
        """
        return {
            "cameras": CAMERA_SPECS,
            "lidar": LIDAR_SPECS,
            "radar": RADAR_SPECS,
            "imu": IMU_SPECS,
            "gps": GPS_SPECS,
            "bev": BEV_SPECS,
        }
    
    def render_sensor_views(
        self,
        surface: 'pygame.Surface',
        layout: str = 'grid'
    ) -> None:
        """
        Render debug visualization of sensor data.
        
        Args:
            surface: PyGame surface to render to
            layout: Layout mode ('grid', 'horizontal', 'vertical')
        
        Note:
            Requires pygame to be installed and initialized.
        """
        try:
            import pygame
        except ImportError:
            raise ImportError("pygame is required for rendering")
        
        surface.fill((20, 20, 20))
        width, height = surface.get_size()
        
        if layout == 'grid':
            # 3x3 grid layout
            cam_w, cam_h = width // 3, height // 3
            
            camera_order = [
                CameraID.FRONT_NARROW, CameraID.FRONT_WIDE, CameraID.FRONT_LEFT,
                CameraID.FRONT_RIGHT, CameraID.REAR, CameraID.REAR_LEFT,
                CameraID.REAR_RIGHT, CameraID.BACKUP
            ]
            
            for i, cam_id in enumerate(camera_order):
                row, col = i // 3, i % 3
                x, y = col * cam_w, row * cam_h
                
                rgb = self.get_camera_feed(cam_id)
                cam_surface = pygame.surfarray.make_surface(
                    np.transpose(rgb, (1, 0, 2))
                )
                cam_surface = pygame.transform.scale(cam_surface, (cam_w - 4, cam_h - 20))
                surface.blit(cam_surface, (x + 2, y + 18))
                
                # Label
                font = pygame.font.Font(None, 20)
                label = font.render(cam_id.name, True, (255, 255, 255))
                surface.blit(label, (x + 5, y + 2))
        
        elif layout == 'horizontal':
            cam_w = width // 8
            cam_h = height
            
            for i, cam_id in enumerate(CameraID):
                x = i * cam_w
                rgb = self.get_camera_feed(cam_id)
                cam_surface = pygame.surfarray.make_surface(
                    np.transpose(rgb, (1, 0, 2))
                )
                cam_surface = pygame.transform.scale(cam_surface, (cam_w - 4, cam_h - 30))
                surface.blit(cam_surface, (x + 2, 28))
                
                font = pygame.font.Font(None, 18)
                label = font.render(cam_id.name[:10], True, (255, 255, 255))
                surface.blit(label, (x + 5, 5))
        
        elif layout == 'vertical':
            cam_h = height // 8
            cam_w = width
            
            for i, cam_id in enumerate(CameraID):
                y = i * cam_h
                rgb = self.get_camera_feed(cam_id)
                cam_surface = pygame.surfarray.make_surface(
                    np.transpose(rgb, (1, 0, 2))
                )
                cam_surface = pygame.transform.scale(cam_surface, (cam_w // 2, cam_h - 4))
                surface.blit(cam_surface, (cam_w // 2 + 2, y + 2))
                
                font = pygame.font.Font(None, 24)
                label = font.render(cam_id.name, True, (255, 255, 255))
                surface.blit(label, (10, y + cam_h // 2 - 10))
    
    def render_bev_view(
        self,
        surface: 'pygame.Surface',
        scale: float = 1.0
    ) -> None:
        """
        Render Bird's Eye View visualization.
        
        Args:
            surface: PyGame surface to render to
            scale: Scale factor for the BEV image
        """
        try:
            import pygame
        except ImportError:
            raise ImportError("pygame is required for rendering")
        
        if self._bev_tensor is None:
            return
        
        # Convert BEV to RGB
        bev_np = self._bev_tensor.cpu().numpy()
        
        # Create composite visualization
        h, w = bev_np.shape[1], bev_np.shape[2]
        vis = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Layer colors (BGR for OpenCV compatibility)
        colors = [
            [50, 100, 50],   # Drivable - green
            [200, 200, 200], # Lane markings - white
            [50, 50, 200],   # Vehicles - red
            [50, 200, 50],   # Pedestrians - green
            [200, 200, 50],  # Traffic - yellow
            [100, 100, 100], # Occupancy - gray
        ]
        
        for i, color in enumerate(colors):
            layer = bev_np[i]
            mask = layer > 0.1
            for c in range(3):
                vis[:, :, c] = np.where(mask, 
                    np.clip(vis[:, :, c] + (layer * color[c] * 255).astype(np.uint8), 0, 255),
                    vis[:, :, c]
                )
        
        # Draw ego vehicle
        ego_x, ego_y = w // 2, h - 10
        cv2 = self._try_import_cv2()
        if cv2:
            cv2.circle(vis, (ego_x, ego_y), 5, (0, 0, 255), -1)
        
        # Scale and convert to surface
        if scale != 1.0:
            new_h, new_w = int(h * scale), int(w * scale)
            if cv2:
                vis = cv2.resize(vis, (new_w, new_h))
        
        # Convert RGB to surface
        vis_surface = pygame.surfarray.make_surface(np.transpose(vis, (1, 0, 2)))
        
        # Center on surface
        sw, sh = surface.get_size()
        x = (sw - vis_surface.get_width()) // 2
        y = (sh - vis_surface.get_height()) // 2
        surface.blit(vis_surface, (x, y))
    
    def _try_import_cv2(self) -> Any:
        """Try to import OpenCV, return None if not available."""
        try:
            import cv2
            return cv2
        except ImportError:
            return None
    
    def reset(self) -> None:
        """Reset all sensors to initial state."""
        self._init_cameras()
        self._lidar_data = None
        self._radar_data = None
        self._imu_data = None
        self._gps_data = None
        self._bev_tensor = None
        self._vehicle_state = None
        self._world_objects = []
        self._timestamp = 0.0
        self._imu_bias_accel = np.zeros(3, dtype=np.float32)
        self._imu_bias_gyro = np.zeros(3, dtype=np.float32)


# =============================================================================
# Utility Functions
# =============================================================================

def create_test_scenario() -> Tuple[VehicleState, List[WorldObject]]:
    """
    Create a test scenario with vehicle state and world objects.
    
    Returns:
        Tuple of (vehicle_state, world_objects) for testing
    """
    vehicle_state = VehicleState(
        position=np.array([0.0, 0.0, 0.5], dtype=np.float32),
        velocity=np.array([10.0, 0.0, 0.0], dtype=np.float32),
        acceleration=np.array([0.5, 0.0, 0.0], dtype=np.float32),
        orientation=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        angular_velocity=np.array([0.0, 0.0, 0.01], dtype=np.float32),
        timestamp=0.0
    )
    
    world_objects = [
        WorldObject(
            object_id=1,
            object_class=ObjectClass.VEHICLE,
            position=np.array([50.0, 5.0, 0.5], dtype=np.float32),
            velocity=np.array([8.0, 0.0, 0.0], dtype=np.float32),
            dimensions=np.array([4.5, 2.0, 1.8], dtype=np.float32),
            orientation=0.0,
            confidence=0.95
        ),
        WorldObject(
            object_id=2,
            object_class=ObjectClass.VEHICLE,
            position=np.array([80.0, -3.0, 0.5], dtype=np.float32),
            velocity=np.array([12.0, 0.0, 0.0], dtype=np.float32),
            dimensions=np.array([4.2, 1.9, 1.6], dtype=np.float32),
            orientation=0.05,
            confidence=0.90
        ),
        WorldObject(
            object_id=3,
            object_class=ObjectClass.PEDESTRIAN,
            position=np.array([30.0, 8.0, 0.0], dtype=np.float32),
            velocity=np.array([1.0, 0.5, 0.0], dtype=np.float32),
            dimensions=np.array([0.5, 0.5, 1.7], dtype=np.float32),
            orientation=0.5,
            confidence=0.85
        ),
        WorldObject(
            object_id=4,
            object_class=ObjectClass.TRAFFIC_LIGHT,
            position=np.array([40.0, 0.0, 3.0], dtype=np.float32),
            velocity=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            dimensions=np.array([0.3, 0.3, 1.0], dtype=np.float32),
            orientation=0.0,
            confidence=0.99
        ),
    ]
    
    return vehicle_state, world_objects


def main():
    """Main function for testing the SensorFusion system."""
    print("=" * 60)
    print('SYNAPSCAPE SensorFusion - "Mapping the Neural Road"')
    print("=" * 60)
    
    # Initialize sensor fusion
    fusion = SensorFusion(device='cpu', seed=42, enable_noise=True)
    
    # Create test scenario
    vehicle_state, world_objects = create_test_scenario()
    
    # Update sensors
    fusion.update(vehicle_state, world_objects, timestamp=0.0)
    
    # Get sensor readings
    print("\n--- Camera Feeds ---")
    for cam_id in CameraID:
        feed = fusion.get_camera_feed(cam_id)
        print(f"{cam_id.name}: shape={feed.shape}, dtype={feed.dtype}")
    
    print("\n--- LiDAR Points ---")
    lidar_points = fusion.get_lidar_points()
    print(f"Points: {lidar_points.shape}")
    if len(lidar_points) > 0:
        print(f"  Range: [{lidar_points[:, :3].min():.2f}, {lidar_points[:, :3].max():.2f}]")
        print(f"  Intensity: [{lidar_points[:, 3].min():.2f}, {lidar_points[:, 3].max():.2f}]")
    
    print("\n--- Radar Detections ---")
    radar_detections = fusion.get_radar_detections()
    print(f"Detections: {len(radar_detections)}")
    for i, (range_m, angle_rad, velocity) in enumerate(radar_detections[:5]):
        print(f"  {i+1}: range={range_m:.1f}m, angle={np.rad2deg(angle_rad):.1f}°, vel={velocity:.1f}m/s")
    
    print("\n--- IMU Reading ---")
    accel, gyro = fusion.get_imu_reading()
    print(f"Acceleration: [{accel[0]:.3f}, {accel[1]:.3f}, {accel[2]:.3f}] m/s²")
    print(f"Gyroscope: [{gyro[0]:.3f}, {gyro[1]:.3f}, {gyro[2]:.3f}] rad/s")
    
    print("\n--- GPS Reading ---")
    pos, vel = fusion.get_gps_reading()
    print(f"Position: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}] m")
    print(f"Velocity: [{vel[0]:.2f}, {vel[1]:.2f}, {vel[2]:.2f}] m/s")
    
    print("\n--- BEV Tensor ---")
    bev = fusion.get_bev_tensor()
    print(f"Shape: {bev.shape}")
    print(f"Device: {bev.device}")
    print(f"Dtype: {bev.dtype}")
    for i, name in enumerate(['Drivable', 'Lane Markings', 'Vehicles', 
                              'Pedestrians', 'Traffic', 'Occupancy']):
        active = (bev[i] > 0.1).sum().item()
        print(f"  Layer {i} ({name}): {active} active pixels")
    
    print("\n" + "=" * 60)
    print("SensorFusion test completed successfully!")
    print("=" * 60)
    
    return fusion


if __name__ == "__main__":
    main()
