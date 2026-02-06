"""
SYNAPSCAPE WorldBuilder Agent
"Mapping the Neural Road"

This module provides the WorldBuilder class for generating and managing
the SYNAPSCAPE FSD Simulator environment, including procedural city generation,
traffic systems, pedestrians, environmental conditions, and static objects.

Author: SYNAPSCAPE Team
Version: 1.0.0
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple, Any, Callable
from collections import deque
import heapq

import numpy as np
import pygame
from pygame import Surface, Color


# =============================================================================
# Enums and Constants
# =============================================================================

class Weather(Enum):
    """Weather conditions affecting simulation."""
    CLEAR = auto()
    RAIN = auto()
    FOG = auto()
    SNOW = auto()


class TimeOfDay(Enum):
    """Time of day affecting lighting and visibility."""
    DAWN = auto()
    DAY = auto()
    DUSK = auto()
    NIGHT = auto()


class RoadCondition(Enum):
    """Road surface conditions affecting friction."""
    DRY = auto()
    WET = auto()
    ICY = auto()


class TrafficLightState(Enum):
    """Traffic light states."""
    GREEN = auto()
    YELLOW = auto()
    RED = auto()


class VehicleType(Enum):
    """Types of vehicles with different characteristics."""
    SEDAN = auto()
    TRUCK = auto()
    MOTORCYCLE = auto()


class TrafficDensity(Enum):
    """Traffic density levels."""
    LOW = 0.3
    MEDIUM = 0.6
    HIGH = 1.0


# Color definitions
COLORS = {
    'road': (50, 50, 50),
    'road_wet': (40, 40, 50),
    'road_icy': (200, 200, 220),
    'lane_marking': (255, 255, 255),
    'lane_marking_yellow': (255, 255, 0),
    'sidewalk': (180, 180, 180),
    'grass': (34, 139, 34),
    'building': (100, 100, 120),
    'building_window': (150, 200, 255),
    'tree_trunk': (139, 90, 43),
    'tree_foliage': (34, 85, 51),
    'traffic_light_red': (255, 0, 0),
    'traffic_light_yellow': (255, 255, 0),
    'traffic_light_green': (0, 255, 0),
    'traffic_light_box': (60, 60, 60),
    'cone': (255, 140, 0),
    'cone_white': (255, 255, 255),
    'sign_background': (255, 255, 255),
    'sign_border': (0, 0, 0),
    'parking_lines': (255, 255, 255),
    'pedestrian': (255, 200, 150),
    'vehicle_sedan': (100, 150, 200),
    'vehicle_truck': (150, 100, 80),
    'vehicle_motorcycle': (200, 100, 100),
    'headlight': (255, 255, 200),
    'taillight': (255, 50, 50),
    'crosswalk': (240, 240, 240),
}


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class Vector2D:
    """2D vector for positions and directions."""
    x: float = 0.0
    y: float = 0.0
    
    def __add__(self, other: Vector2D) -> Vector2D:
        return Vector2D(self.x + other.x, self.y + other.y)
    
    def __sub__(self, other: Vector2D) -> Vector2D:
        return Vector2D(self.x - other.x, self.y - other.y)
    
    def __mul__(self, scalar: float) -> Vector2D:
        return Vector2D(self.x * scalar, self.y * scalar)
    
    def __truediv__(self, scalar: float) -> Vector2D:
        return Vector2D(self.x / scalar, self.y / scalar)
    
    def magnitude(self) -> float:
        return math.sqrt(self.x**2 + self.y**2)
    
    def normalized(self) -> Vector2D:
        mag = self.magnitude()
        if mag > 0:
            return self / mag
        return Vector2D(0, 0)
    
    def distance_to(self, other: Vector2D) -> float:
        return (self - other).magnitude()
    
    def rotate(self, angle: float) -> Vector2D:
        """Rotate vector by angle in radians."""
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        return Vector2D(
            self.x * cos_a - self.y * sin_a,
            self.x * sin_a + self.y * cos_a
        )
    
    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)
    
    def to_int_tuple(self) -> Tuple[int, int]:
        return (int(self.x), int(self.y))


@dataclass
class BoundingBox:
    """Axis-aligned bounding box."""
    center: Vector2D
    width: float
    height: float
    rotation: float = 0.0
    
    def corners(self) -> List[Vector2D]:
        """Get corners of bounding box."""
        half_w = self.width / 2
        half_h = self.height / 2
        local_corners = [
            Vector2D(-half_w, -half_h),
            Vector2D(half_w, -half_h),
            Vector2D(half_w, half_h),
            Vector2D(-half_w, half_h)
        ]
        # Rotate and translate
        rotated = [c.rotate(self.rotation) for c in local_corners]
        return [c + self.center for c in rotated]
    
    def contains(self, point: Vector2D) -> bool:
        """Check if point is inside bounding box."""
        # Transform point to local coordinates
        local = point - self.center
        local = local.rotate(-self.rotation)
        half_w = self.width / 2
        half_h = self.height / 2
        return abs(local.x) <= half_w and abs(local.y) <= half_h
    
    def intersects(self, other: BoundingBox) -> bool:
        """Check if this bounding box intersects with another."""
        # Simple circle-based check for performance
        distance = self.center.distance_to(other.center)
        max_dist = max(self.width, self.height) / 2 + max(other.width, other.height) / 2
        return distance < max_dist


@dataclass
class Lane:
    """Represents a single lane on a road."""
    id: int
    road_id: int
    index: int  # Lane index from center (0 = center)
    width: float
    direction: Vector2D
    start_pos: Vector2D
    end_pos: Vector2D
    is_opposite: bool = False
    speed_limit: float = 13.89  # m/s (50 km/h default)
    
    def get_center_line(self) -> Tuple[Vector2D, Vector2D]:
        """Get the center line of this lane."""
        return (self.start_pos, self.end_pos)
    
    def distance_to_point(self, point: Vector2D) -> float:
        """Calculate perpendicular distance from point to lane center."""
        # Project point onto lane line
        lane_vec = self.end_pos - self.start_pos
        point_vec = point - self.start_pos
        lane_len_sq = lane_vec.x**2 + lane_vec.y**2
        
        if lane_len_sq == 0:
            return point.distance_to(self.start_pos)
        
        t = max(0, min(1, (point_vec.x * lane_vec.x + point_vec.y * lane_vec.y) / lane_len_sq))
        projection = self.start_pos + lane_vec * t
        return point.distance_to(projection)
    
    def closest_point(self, point: Vector2D) -> Vector2D:
        """Find closest point on lane center line to given point."""
        lane_vec = self.end_pos - self.start_pos
        point_vec = point - self.start_pos
        lane_len_sq = lane_vec.x**2 + lane_vec.y**2
        
        if lane_len_sq == 0:
            return self.start_pos
        
        t = max(0, min(1, (point_vec.x * lane_vec.x + point_vec.y * lane_vec.y) / lane_len_sq))
        return self.start_pos + lane_vec * t


@dataclass
class Road:
    """Represents a road segment with multiple lanes."""
    id: int
    start: Vector2D
    end: Vector2D
    num_lanes: int
    lane_width: float = 3.5
    lanes: List[Lane] = field(default_factory=list)
    has_sidewalk: bool = True
    sidewalk_width: float = 2.0
    road_type: str = "street"  # street, highway, ramp
    
    def __post_init__(self):
        if not self.lanes:
            self._generate_lanes()
    
    def _generate_lanes(self):
        """Generate lanes for this road."""
        direction = (self.end - self.start).normalized()
        perpendicular = direction.rotate(math.pi / 2)
        road_width = self.num_lanes * self.lane_width
        
        for i in range(self.num_lanes):
            # Offset from center
            offset = (i - (self.num_lanes - 1) / 2) * self.lane_width
            lane_center_offset = perpendicular * offset
            
            lane = Lane(
                id=self.id * 100 + i,
                road_id=self.id,
                index=i,
                width=self.lane_width,
                direction=direction,
                start_pos=self.start + lane_center_offset,
                end_pos=self.end + lane_center_offset,
                speed_limit=22.22 if self.road_type == "highway" else 13.89
            )
            self.lanes.append(lane)
    
    def get_total_width(self) -> float:
        """Get total width including sidewalks."""
        width = self.num_lanes * self.lane_width
        if self.has_sidewalk:
            width += 2 * self.sidewalk_width
        return width
    
    def get_lane_at_position(self, position: Vector2D) -> Optional[Lane]:
        """Get the lane at a given position."""
        closest_lane = None
        min_distance = float('inf')
        
        for lane in self.lanes:
            dist = lane.distance_to_point(position)
            if dist < min_distance and dist < lane.width:
                min_distance = dist
                closest_lane = lane
        
        return closest_lane


@dataclass
class Intersection:
    """Represents a road intersection with traffic lights."""
    id: int
    position: Vector2D
    connected_roads: List[int] = field(default_factory=list)
    traffic_lights: Dict[int, TrafficLightState] = field(default_factory=dict)
    traffic_light_timers: Dict[int, float] = field(default_factory=dict)
    cycle_time: float = 10.0  # Seconds per state
    yellow_time: float = 3.0
    
    def __post_init__(self):
        if not self.traffic_lights:
            for road_id in self.connected_roads:
                self.traffic_lights[road_id] = TrafficLightState.RED
                self.traffic_light_timers[road_id] = 0.0
        
        # Initialize first road as green
        if self.connected_roads:
            self.traffic_lights[self.connected_roads[0]] = TrafficLightState.GREEN
    
    def update(self, dt: float):
        """Update traffic light states."""
        for road_id in self.connected_roads:
            self.traffic_light_timers[road_id] += dt
            state = self.traffic_lights[road_id]
            timer = self.traffic_light_timers[road_id]
            
            if state == TrafficLightState.GREEN and timer >= self.cycle_time:
                self.traffic_lights[road_id] = TrafficLightState.YELLOW
                self.traffic_light_timers[road_id] = 0.0
            elif state == TrafficLightState.YELLOW and timer >= self.yellow_time:
                self.traffic_lights[road_id] = TrafficLightState.RED
                self.traffic_light_timers[road_id] = 0.0
                # Set next road to green
                self._advance_green()
    
    def _advance_green(self):
        """Advance green light to next road in sequence."""
        # Find current green road
        green_idx = -1
        for i, road_id in enumerate(self.connected_roads):
            if self.traffic_lights[road_id] == TrafficLightState.GREEN:
                green_idx = i
                break
        
        # Set next road to green
        if green_idx >= 0:
            next_idx = (green_idx + 1) % len(self.connected_roads)
            next_road = self.connected_roads[next_idx]
            self.traffic_lights[next_road] = TrafficLightState.GREEN
            self.traffic_light_timers[next_road] = 0.0
    
    def get_light_state(self, road_id: int) -> TrafficLightState:
        """Get traffic light state for a road."""
        return self.traffic_lights.get(road_id, TrafficLightState.RED)


@dataclass
class Roundabout:
    """Represents a roundabout with yield rules."""
    id: int
    center: Vector2D
    radius: float
    entry_roads: List[int] = field(default_factory=list)
    exit_roads: List[int] = field(default_factory=list)
    
    def is_inside(self, position: Vector2D) -> bool:
        """Check if position is inside roundabout."""
        return position.distance_to(self.center) < self.radius
    
    def get_yield_position(self, entry_road_id: int) -> Vector2D:
        """Get the yield position for an entry road."""
        # Calculate yield point just before entering roundabout
        direction = (self.center - self._get_entry_position(entry_road_id)).normalized()
        return self.center - direction * (self.radius + 5)
    
    def _get_entry_position(self, road_id: int) -> Vector2D:
        """Get entry position for a road (placeholder)."""
        # This would be calculated based on actual road geometry
        return self.center + Vector2D(self.radius + 10, 0)


@dataclass
class Vehicle:
    """NPC vehicle in the simulation."""
    id: int
    position: Vector2D
    velocity: Vector2D
    vehicle_type: VehicleType
    heading: float = 0.0
    target_speed: float = 13.89
    current_lane: Optional[int] = None
    route: List[int] = field(default_factory=list)
    route_index: int = 0
    behavior_state: str = "cruise"
    length: float = 4.5
    width: float = 1.8
    max_acceleration: float = 2.0
    max_deceleration: float = 6.0
    color: Tuple[int, int, int] = (100, 150, 200)
    headlights_on: bool = False
    
    def __post_init__(self):
        if self.vehicle_type == VehicleType.TRUCK:
            self.length = 12.0
            self.width = 2.5
            self.max_acceleration = 1.0
            self.max_deceleration = 4.0
            self.color = COLORS['vehicle_truck']
        elif self.vehicle_type == VehicleType.MOTORCYCLE:
            self.length = 2.0
            self.width = 0.8
            self.max_acceleration = 4.0
            self.max_deceleration = 8.0
            self.color = COLORS['vehicle_motorcycle']
        else:
            self.color = COLORS['vehicle_sedan']
    
    def get_bounding_box(self) -> BoundingBox:
        """Get vehicle bounding box."""
        return BoundingBox(
            center=self.position,
            width=self.width,
            height=self.length,
            rotation=self.heading
        )
    
    def update(self, dt: float, world: 'WorldBuilder'):
        """Update vehicle state."""
        # Update behavior based on surroundings
        self._update_behavior(world)
        
        # Apply acceleration/deceleration
        current_speed = self.velocity.magnitude()
        
        if self.behavior_state == "cruise":
            if current_speed < self.target_speed:
                new_speed = min(current_speed + self.max_acceleration * dt, self.target_speed)
            else:
                new_speed = max(current_speed - self.max_deceleration * 0.1 * dt, self.target_speed)
        elif self.behavior_state == "follow":
            new_speed = max(current_speed - self.max_deceleration * dt, 0)
        elif self.behavior_state == "lane_change":
            new_speed = current_speed * 0.95  # Slight slowdown during lane change
        else:
            new_speed = current_speed
        
        # Update velocity
        if current_speed > 0:
            direction = self.velocity.normalized()
            self.velocity = direction * new_speed
        else:
            self.velocity = Vector2D(math.cos(self.heading), math.sin(self.heading)) * new_speed
        
        # Update position
        self.position = self.position + self.velocity * dt
        
        # Update heading
        if self.velocity.magnitude() > 0.1:
            self.heading = math.atan2(self.velocity.y, self.velocity.x)
    
    def _update_behavior(self, world: 'WorldBuilder'):
        """Update vehicle behavior based on surroundings."""
        # Check for vehicles ahead
        ahead_dist = self._distance_to_vehicle_ahead(world)
        
        if ahead_dist < 15:  # Vehicle close ahead
            self.behavior_state = "follow"
        elif ahead_dist > 30 and random.random() < 0.01:  # Random lane change
            self.behavior_state = "lane_change"
        else:
            self.behavior_state = "cruise"
    
    def _distance_to_vehicle_ahead(self, world: 'WorldBuilder') -> float:
        """Calculate distance to vehicle ahead in same lane."""
        min_dist = float('inf')
        
        for vehicle in world.vehicles:
            if vehicle.id != self.id and vehicle.current_lane == self.current_lane:
                # Check if vehicle is ahead
                rel_pos = vehicle.position - self.position
                forward = Vector2D(math.cos(self.heading), math.sin(self.heading))
                dot = rel_pos.x * forward.x + rel_pos.y * forward.y
                
                if dot > 0:  # Vehicle is ahead
                    dist = rel_pos.magnitude()
                    min_dist = min(min_dist, dist)
        
        return min_dist


@dataclass
class Pedestrian:
    """Pedestrian in the simulation."""
    id: int
    position: Vector2D
    velocity: Vector2D
    heading: float = 0.0
    walk_speed: float = 1.4  # m/s average walking speed
    target_position: Optional[Vector2D] = None
    is_crossing: bool = False
    is_jaywalking: bool = False
    crosswalk_id: Optional[int] = None
    state: str = "waiting"  # waiting, walking, crossed
    wait_timer: float = 0.0
    
    def update(self, dt: float, world: 'WorldBuilder'):
        """Update pedestrian state."""
        if self.state == "waiting":
            self.wait_timer += dt
            # Start crossing after random wait
            if self.wait_timer > random.uniform(1, 5):
                self.state = "walking"
                if self.target_position:
                    direction = (self.target_position - self.position).normalized()
                    self.velocity = direction * self.walk_speed
                    self.heading = math.atan2(direction.y, direction.x)
        
        elif self.state == "walking":
            # Move towards target
            if self.target_position:
                to_target = self.target_position - self.position
                if to_target.magnitude() < 0.5:
                    self.state = "crossed"
                    self.velocity = Vector2D(0, 0)
                else:
                    self.position = self.position + self.velocity * dt
        
        elif self.state == "crossed":
            # Despawn or wait
            pass


@dataclass
class Crosswalk:
    """Pedestrian crosswalk."""
    id: int
    start: Vector2D
    end: Vector2D
    width: float = 3.0
    
    def get_center(self) -> Vector2D:
        """Get center of crosswalk."""
        return (self.start + self.end) / 2
    
    def contains(self, position: Vector2D) -> bool:
        """Check if position is on crosswalk."""
        # Project onto crosswalk line
        line_vec = self.end - self.start
        pos_vec = position - self.start
        line_len_sq = line_vec.x**2 + line_vec.y**2
        
        if line_len_sq == 0:
            return position.distance_to(self.start) < self.width
        
        t = max(0, min(1, (pos_vec.x * line_vec.x + pos_vec.y * line_vec.y) / line_len_sq))
        projection = self.start + line_vec * t
        return position.distance_to(projection) < self.width / 2


@dataclass
class ParkingSpot:
    """Parking spot location."""
    id: int
    position: Vector2D
    heading: float
    spot_type: str = "parallel"  # parallel, perpendicular
    occupied: bool = False
    width: float = 2.5
    length: float = 5.0
    
    def get_bounding_box(self) -> BoundingBox:
        """Get parking spot bounding box."""
        return BoundingBox(
            center=self.position,
            width=self.width,
            height=self.length,
            rotation=self.heading
        )


@dataclass
class Building:
    """Static building object."""
    id: int
    position: Vector2D
    width: float
    height: float
    rotation: float = 0.0
    building_type: str = "residential"
    
    def get_bounding_box(self) -> BoundingBox:
        """Get building bounding box."""
        return BoundingBox(
            center=self.position,
            width=self.width,
            height=self.height,
            rotation=self.rotation
        )


@dataclass
class Tree:
    """Static tree object."""
    id: int
    position: Vector2D
    trunk_radius: float = 0.3
    foliage_radius: float = 3.0
    
    def get_bounding_box(self) -> BoundingBox:
        """Get tree bounding box."""
        return BoundingBox(
            center=self.position,
            width=self.foliage_radius * 2,
            height=self.foliage_radius * 2,
            rotation=0.0
        )


@dataclass
class TrafficSign:
    """Traffic sign object."""
    id: int
    position: Vector2D
    sign_type: str  # stop, yield, speed_limit, etc.
    value: Optional[float] = None  # For speed limits
    heading: float = 0.0


@dataclass
class ConstructionZone:
    """Construction zone with cones and barriers."""
    id: int
    position: Vector2D
    width: float
    length: float
    heading: float = 0.0
    cones: List[Vector2D] = field(default_factory=list)
    
    def __post_init__(self):
        if not self.cones:
            self._generate_cones()
    
    def _generate_cones(self):
        """Generate cone positions around construction zone."""
        num_cones = int((self.width + self.length) / 3)
        for i in range(num_cones):
            t = i / max(num_cones - 1, 1)
            # Place cones around perimeter
            if t < 0.25:
                x = -self.width / 2 + t * 4 * self.width
                y = -self.length / 2
            elif t < 0.5:
                x = self.width / 2
                y = -self.length / 2 + (t - 0.25) * 4 * self.length
            elif t < 0.75:
                x = self.width / 2 - (t - 0.5) * 4 * self.width
                y = self.length / 2
            else:
                x = -self.width / 2
                y = self.length / 2 - (t - 0.75) * 4 * self.length
            
            # Rotate and translate
            pos = Vector2D(x, y).rotate(self.heading) + self.position
            self.cones.append(pos)


# =============================================================================
# WorldBuilder Class
# =============================================================================

class WorldBuilder:
    """
    WorldBuilder agent for SYNAPSCAPE FSD Simulator.
    
    Generates and manages the simulation environment including:
    - Procedural city generation with road networks
    - Traffic system with NPC vehicles
    - Pedestrian system
    - Environmental conditions (weather, time of day)
    - Static objects (buildings, trees, signs)
    
    Tagline: "Mapping the Neural Road"
    
    Attributes:
        width: World width in meters
        height: World height in meters
        seed: Random seed for reproducible generation
        roads: Dictionary of Road objects
        intersections: Dictionary of Intersection objects
        roundabouts: Dictionary of Roundabout objects
        vehicles: List of NPC vehicles
        pedestrians: List of pedestrians
        buildings: Dictionary of Building objects
        trees: Dictionary of Tree objects
        signs: Dictionary of TrafficSign objects
        crosswalks: Dictionary of Crosswalk objects
        parking_spots: Dictionary of ParkingSpot objects
        construction_zones: Dictionary of ConstructionZone objects
        weather: Current weather condition
        time_of_day: Current time of day
        road_condition: Current road condition
        traffic_density: Current traffic density level
    """
    
    def __init__(
        self,
        width: float = 2000.0,
        height: float = 2000.0,
        seed: Optional[int] = None,
        traffic_density: TrafficDensity = TrafficDensity.MEDIUM
    ):
        """
        Initialize the WorldBuilder.
        
        Args:
            width: World width in meters
            height: World height in meters
            seed: Random seed for reproducible generation
            traffic_density: Traffic density level
        """
        self.width = width
        self.height = height
        self.seed = seed
        self.traffic_density = traffic_density
        
        # Set random seed if provided
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # World objects
        self.roads: Dict[int, Road] = {}
        self.intersections: Dict[int, Intersection] = {}
        self.roundabouts: Dict[int, Roundabout] = {}
        self.vehicles: List[Vehicle] = []
        self.pedestrians: List[Pedestrian] = []
        self.buildings: Dict[int, Building] = {}
        self.trees: Dict[int, Tree] = {}
        self.signs: Dict[int, TrafficSign] = {}
        self.crosswalks: Dict[int, Crosswalk] = {}
        self.parking_spots: Dict[int, ParkingSpot] = {}
        self.construction_zones: Dict[int, ConstructionZone] = {}
        
        # Environmental conditions
        self.weather: Weather = Weather.CLEAR
        self.time_of_day: TimeOfDay = TimeOfDay.DAY
        self.road_condition: RoadCondition = RoadCondition.DRY
        
        # Simulation state
        self.simulation_time: float = 0.0
        self.vehicle_spawn_timer: float = 0.0
        self.pedestrian_spawn_timer: float = 0.0
        self.next_id: int = 0
        
        # Rendering scale (pixels per meter)
        self.scale: float = 5.0
        self.offset: Vector2D = Vector2D(width / 2, height / 2)
        
        # Generate initial city if seed provided
        if seed is not None:
            self.generate_city(seed)
    
    def _get_next_id(self) -> int:
        """Get next unique ID."""
        self.next_id += 1
        return self.next_id
    
    def generate_city(self, seed: int, block_size: float = 200.0, num_blocks: int = 5):
        """
        Generate a new city layout.
        
        Creates a grid-based road network with intersections, buildings,
        trees, and other static objects.
        
        Args:
            seed: Random seed for reproducible generation
            block_size: Size of city blocks in meters
            num_blocks: Number of blocks in each direction
        """
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        
        # Clear existing world
        self.reset()
        
        # Generate grid road network
        self._generate_grid_roads(block_size, num_blocks)
        
        # Generate intersections
        self._generate_intersections()
        
        # Generate buildings
        self._generate_buildings(block_size, num_blocks)
        
        # Generate trees
        self._generate_trees()
        
        # Generate traffic signs
        self._generate_traffic_signs()
        
        # Generate crosswalks
        self._generate_crosswalks()
        
        # Generate parking spots
        self._generate_parking_spots()
        
        # Generate construction zones
        self._generate_construction_zones()
        
        print(f"Generated city with {len(self.roads)} roads, {len(self.intersections)} intersections")
    
    def _generate_grid_roads(self, block_size: float, num_blocks: int):
        """Generate grid-based road network."""
        center_offset = (num_blocks * block_size) / 2
        
        # Horizontal roads
        for i in range(num_blocks + 1):
            y = i * block_size - center_offset
            for j in range(num_blocks):
                x1 = j * block_size - center_offset
                x2 = (j + 1) * block_size - center_offset
                
                road = Road(
                    id=self._get_next_id(),
                    start=Vector2D(x1, y),
                    end=Vector2D(x2, y),
                    num_lanes=random.choice([2, 2, 2, 4]),  # Mostly 2-lane
                    lane_width=3.5
                )
                self.roads[road.id] = road
        
        # Vertical roads
        for i in range(num_blocks + 1):
            x = i * block_size - center_offset
            for j in range(num_blocks):
                y1 = j * block_size - center_offset
                y2 = (j + 1) * block_size - center_offset
                
                road = Road(
                    id=self._get_next_id(),
                    start=Vector2D(x, y1),
                    end=Vector2D(x, y2),
                    num_lanes=random.choice([2, 2, 2, 4]),
                    lane_width=3.5
                )
                self.roads[road.id] = road
        
        # Add some diagonal/highway roads
        if num_blocks >= 4:
            # Main highway
            highway = Road(
                id=self._get_next_id(),
                start=Vector2D(-center_offset, 0),
                end=Vector2D(center_offset, 0),
                num_lanes=6,
                lane_width=3.5,
                road_type="highway"
            )
            self.roads[highway.id] = highway
    
    def _generate_intersections(self):
        """Generate intersections at road crossings."""
        # Find road crossings
        road_list = list(self.roads.values())
        
        for i, road1 in enumerate(road_list):
            for road2 in road_list[i+1:]:
                # Check if roads intersect
                intersection_pos = self._line_intersection(
                    road1.start, road1.end,
                    road2.start, road2.end
                )
                
                if intersection_pos is not None:
                    # Create intersection
                    intersection = Intersection(
                        id=self._get_next_id(),
                        position=intersection_pos,
                        connected_roads=[road1.id, road2.id],
                        cycle_time=random.uniform(8, 15),
                        yellow_time=random.uniform(2, 4)
                    )
                    self.intersections[intersection.id] = intersection
    
    def _line_intersection(
        self,
        p1: Vector2D, p2: Vector2D,
        p3: Vector2D, p4: Vector2D
    ) -> Optional[Vector2D]:
        """Calculate intersection point of two line segments."""
        x1, y1 = p1.x, p1.y
        x2, y2 = p2.x, p2.y
        x3, y3 = p3.x, p3.y
        x4, y4 = p4.x, p4.y
        
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        
        if abs(denom) < 1e-6:
            return None  # Lines are parallel
        
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
        
        if 0 <= t <= 1 and 0 <= u <= 1:
            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)
            return Vector2D(x, y)
        
        return None
    
    def _generate_buildings(self, block_size: float, num_blocks: int):
        """Generate buildings in city blocks."""
        center_offset = (num_blocks * block_size) / 2
        building_id = 0
        
        for i in range(num_blocks):
            for j in range(num_blocks):
                # Block center
                block_x = (i + 0.5) * block_size - center_offset
                block_y = (j + 0.5) * block_size - center_offset
                
                # Generate 1-3 buildings per block
                num_buildings = random.randint(1, 3)
                
                for _ in range(num_buildings):
                    offset_x = random.uniform(-block_size * 0.3, block_size * 0.3)
                    offset_y = random.uniform(-block_size * 0.3, block_size * 0.3)
                    
                    building = Building(
                        id=self._get_next_id(),
                        position=Vector2D(block_x + offset_x, block_y + offset_y),
                        width=random.uniform(30, 80),
                        height=random.uniform(30, 80),
                        rotation=random.uniform(0, math.pi / 2),
                        building_type=random.choice(["residential", "commercial", "industrial"])
                    )
                    self.buildings[building.id] = building
    
    def _generate_trees(self):
        """Generate trees around the city."""
        num_trees = int((self.width * self.height) / 10000)  # Density based
        
        for _ in range(num_trees):
            position = Vector2D(
                random.uniform(-self.width / 2, self.width / 2),
                random.uniform(-self.height / 2, self.height / 2)
            )
            
            # Check if position is on road
            on_road = False
            for road in self.roads.values():
                if road.get_lane_at_position(position) is not None:
                    on_road = True
                    break
            
            if not on_road:
                tree = Tree(
                    id=self._get_next_id(),
                    position=position,
                    trunk_radius=random.uniform(0.2, 0.5),
                    foliage_radius=random.uniform(2, 5)
                )
                self.trees[tree.id] = tree
    
    def _generate_traffic_signs(self):
        """Generate traffic signs at intersections."""
        for intersection in self.intersections.values():
            for road_id in intersection.connected_roads:
                if road_id in self.roads:
                    road = self.roads[road_id]
                    
                    # Add stop or yield sign
                    sign_type = random.choice(["stop", "yield", "speed_limit"])
                    
                    # Position sign near intersection
                    direction = (road.end - road.start).normalized()
                    sign_pos = intersection.position - direction * 15
                    
                    sign = TrafficSign(
                        id=self._get_next_id(),
                        position=sign_pos,
                        sign_type=sign_type,
                        value=50 if sign_type == "speed_limit" else None,
                        heading=math.atan2(direction.y, direction.x)
                    )
                    self.signs[sign.id] = sign
    
    def _generate_crosswalks(self):
        """Generate crosswalks at intersections."""
        for intersection in self.intersections.values():
            for road_id in intersection.connected_roads:
                if road_id in self.roads:
                    road = self.roads[road_id]
                    
                    # Create crosswalk perpendicular to road
                    direction = (road.end - road.start).normalized()
                    perp = direction.rotate(math.pi / 2)
                    
                    # Crosswalk on each side of intersection
                    for offset in [-10, 10]:
                        crosswalk_pos = intersection.position + direction * offset
                        
                        crosswalk = Crosswalk(
                            id=self._get_next_id(),
                            start=crosswalk_pos - perp * 5,
                            end=crosswalk_pos + perp * 5,
                            width=3.0
                        )
                        self.crosswalks[crosswalk.id] = crosswalk
    
    def _generate_parking_spots(self):
        """Generate parking spots along roads."""
        for road in self.roads.values():
            if road.road_type != "highway":
                # Generate parallel parking along road
                road_length = (road.end - road.start).magnitude()
                num_spots = int(road_length / 8)
                
                direction = (road.end - road.start).normalized()
                perp = direction.rotate(math.pi / 2)
                
                for i in range(num_spots):
                    t = (i + 0.5) / num_spots
                    base_pos = road.start + (road.end - road.start) * t
                    
                    # Offset to side of road
                    road_width = road.get_total_width() / 2 + 2
                    spot_pos = base_pos + perp * road_width
                    
                    spot = ParkingSpot(
                        id=self._get_next_id(),
                        position=spot_pos,
                        heading=math.atan2(direction.y, direction.x),
                        spot_type="parallel",
                        occupied=random.random() < 0.3
                    )
                    self.parking_spots[spot.id] = spot
    
    def _generate_construction_zones(self):
        """Generate random construction zones."""
        num_zones = random.randint(1, 3)
        
        for _ in range(num_zones):
            # Place on a random road
            road = random.choice(list(self.roads.values()))
            
            t = random.uniform(0.2, 0.8)
            position = road.start + (road.end - road.start) * t
            
            zone = ConstructionZone(
                id=self._get_next_id(),
                position=position,
                width=random.uniform(5, 10),
                length=random.uniform(10, 30),
                heading=math.atan2(
                    (road.end - road.start).y,
                    (road.end - road.start).x
                )
            )
            self.construction_zones[zone.id] = zone


    # ======================================================================
    # Environment Control Methods
    # ======================================================================
    
    def set_weather(self, weather: Weather):
        """
        Set the weather condition.
        
        Args:
            weather: New weather condition
        """
        self.weather = weather
        
        # Update road condition based on weather
        if weather == Weather.CLEAR:
            self.road_condition = RoadCondition.DRY
        elif weather == Weather.RAIN:
            self.road_condition = RoadCondition.WET
        elif weather == Weather.SNOW:
            self.road_condition = RoadCondition.ICY
        elif weather == Weather.FOG:
            self.road_condition = RoadCondition.WET if random.random() < 0.5 else RoadCondition.DRY
    
    def set_time_of_day(self, time: TimeOfDay):
        """
        Set the time of day.
        
        Args:
            time: New time of day
        """
        self.time_of_day = time
        
        # Update vehicle headlights
        headlights_on = time in [TimeOfDay.DUSK, TimeOfDay.NIGHT]
        for vehicle in self.vehicles:
            vehicle.headlights_on = headlights_on
    
    def get_friction_coefficient(self) -> float:
        """
        Get current friction coefficient based on road conditions.
        
        Returns:
            Friction coefficient (0-1)
        """
        friction_map = {
            RoadCondition.DRY: 0.9,
            RoadCondition.WET: 0.6,
            RoadCondition.ICY: 0.2
        }
        return friction_map.get(self.road_condition, 0.9)
    
    def get_visibility(self) -> float:
        """
        Get current visibility in meters.
        
        Returns:
            Visibility distance in meters
        """
        base_visibility = 200.0
        
        # Weather effects
        if self.weather == Weather.FOG:
            base_visibility = 30.0
        elif self.weather == Weather.RAIN:
            base_visibility = 100.0
        elif self.weather == Weather.SNOW:
            base_visibility = 50.0
        
        # Time of day effects
        if self.time_of_day == TimeOfDay.NIGHT:
            base_visibility *= 0.5
        elif self.time_of_day == TimeOfDay.DUSK:
            base_visibility *= 0.7
        
        return base_visibility
    
    # ======================================================================
    # Simulation Control Methods
    # ======================================================================
    
    def reset(self):
        """
        Clear all dynamic objects from the world.
        
        Removes all vehicles, pedestrians, and resets spawn timers.
        Static objects (roads, buildings, etc.) are preserved.
        """
        self.vehicles.clear()
        self.pedestrians.clear()
        self.vehicle_spawn_timer = 0.0
        self.pedestrian_spawn_timer = 0.0
        self.simulation_time = 0.0
        print("World reset: all dynamic objects cleared")
    
    def step(self, dt: float):
        """
        Update the world state for one simulation step.
        
        Updates traffic lights, NPC vehicles, pedestrians, and spawns
        new entities based on traffic density.
        
        Args:
            dt: Time step in seconds
        """
        self.simulation_time += dt
        
        # Update traffic lights
        for intersection in self.intersections.values():
            intersection.update(dt)
        
        # Update vehicles
        for vehicle in self.vehicles:
            vehicle.update(dt, self)
        
        # Update pedestrians
        for pedestrian in self.pedestrians:
            pedestrian.update(dt, self)
        
        # Spawn new vehicles
        self._spawn_vehicles(dt)
        
        # Spawn new pedestrians
        self._spawn_pedestrians(dt)
        
        # Remove vehicles that are out of bounds or completed routes
        self._cleanup_vehicles()
        
        # Remove pedestrians that have crossed
        self._cleanup_pedestrians()
    
    def _spawn_vehicles(self, dt: float):
        """Spawn new vehicles based on traffic density."""
        self.vehicle_spawn_timer += dt
        
        # Spawn rate based on density
        spawn_interval = 5.0 / self.traffic_density.value
        
        if self.vehicle_spawn_timer >= spawn_interval:
            self.vehicle_spawn_timer = 0.0
            
            # Limit total vehicles
            max_vehicles = int(50 * self.traffic_density.value)
            if len(self.vehicles) >= max_vehicles:
                return
            
            # Spawn vehicle on random road
            if self.roads:
                road = random.choice(list(self.roads.values()))
                
                # Choose random position along road
                t = random.uniform(0.1, 0.9)
                spawn_pos = road.start + (road.end - road.start) * t
                
                # Choose random lane
                if road.lanes:
                    lane = random.choice(road.lanes)
                    
                    # Offset to lane center
                    direction = (road.end - road.start).normalized()
                    perp = direction.rotate(math.pi / 2)
                    lane_offset = perp * (lane.index - (road.num_lanes - 1) / 2) * road.lane_width
                    spawn_pos = spawn_pos + lane_offset
                    
                    # Create vehicle
                    vehicle_type = random.choice([
                        VehicleType.SEDAN, VehicleType.SEDAN, 
                        VehicleType.SEDAN, VehicleType.TRUCK, 
                        VehicleType.MOTORCYCLE
                    ])
                    
                    vehicle = Vehicle(
                        id=self._get_next_id(),
                        position=spawn_pos,
                        velocity=direction * random.uniform(8, 15),
                        vehicle_type=vehicle_type,
                        heading=math.atan2(direction.y, direction.x),
                        target_speed=lane.speed_limit * random.uniform(0.8, 1.0),
                        current_lane=lane.id,
                        headlights_on=self.time_of_day in [TimeOfDay.DUSK, TimeOfDay.NIGHT]
                    )
                    
                    # Check collision with existing vehicles
                    if not self._check_vehicle_collision(vehicle):
                        self.vehicles.append(vehicle)
    
    def _spawn_pedestrians(self, dt: float):
        """Spawn new pedestrians at crosswalks."""
        self.pedestrian_spawn_timer += dt
        
        # Spawn rate based on density
        spawn_interval = 3.0 / self.traffic_density.value
        
        if self.pedestrian_spawn_timer >= spawn_interval:
            self.pedestrian_spawn_timer = 0.0
            
            # Limit total pedestrians
            max_pedestrians = int(20 * self.traffic_density.value)
            if len(self.pedestrians) >= max_pedestrians:
                return
            
            # Spawn at random crosswalk
            if self.crosswalks:
                crosswalk = random.choice(list(self.crosswalks.values()))
                
                # Random jaywalking
                is_jaywalking = random.random() < 0.1
                
                pedestrian = Pedestrian(
                    id=self._get_next_id(),
                    position=crosswalk.start,
                    velocity=Vector2D(0, 0),
                    target_position=crosswalk.end,
                    is_crossing=True,
                    is_jaywalking=is_jaywalking,
                    crosswalk_id=crosswalk.id,
                    state="waiting"
                )
                
                self.pedestrians.append(pedestrian)
    
    def _check_vehicle_collision(self, new_vehicle: Vehicle) -> bool:
        """Check if new vehicle collides with existing vehicles."""
        new_box = new_vehicle.get_bounding_box()
        
        for vehicle in self.vehicles:
            existing_box = vehicle.get_bounding_box()
            if new_box.intersects(existing_box):
                return True
        
        return False
    
    def _cleanup_vehicles(self):
        """Remove vehicles that are out of bounds or completed routes."""
        vehicles_to_remove = []
        
        for vehicle in self.vehicles:
            # Check if out of bounds
            if abs(vehicle.position.x) > self.width / 2 + 100:
                vehicles_to_remove.append(vehicle)
            elif abs(vehicle.position.y) > self.height / 2 + 100:
                vehicles_to_remove.append(vehicle)
        
        for vehicle in vehicles_to_remove:
            self.vehicles.remove(vehicle)
    
    def _cleanup_pedestrians(self):
        """Remove pedestrians that have crossed."""
        pedestrians_to_remove = []
        
        for pedestrian in self.pedestrians:
            if pedestrian.state == "crossed":
                pedestrians_to_remove.append(pedestrian)
        
        for pedestrian in pedestrians_to_remove:
            self.pedestrians.remove(pedestrian)
    
    # ======================================================================
    # Query Methods
    # ======================================================================
    
    def get_road_features(self, position: Vector2D) -> Dict[str, Any]:
        """
        Get road features at a given position.
        
        Args:
            position: Position to query
            
        Returns:
            Dictionary containing:
                - lane: Lane object at position (or None)
                - speed_limit: Speed limit in m/s
                - curvature: Road curvature estimate
                - road_type: Type of road
                - distance_to_intersection: Distance to nearest intersection
                - traffic_light_state: State of nearest traffic light
        """
        features = {
            'lane': None,
            'speed_limit': 0.0,
            'curvature': 0.0,
            'road_type': None,
            'distance_to_intersection': float('inf'),
            'traffic_light_state': None
        }
        
        # Find closest lane
        closest_road = None
        closest_lane = None
        min_distance = float('inf')
        
        for road in self.roads.values():
            lane = road.get_lane_at_position(position)
            if lane is not None:
                dist = lane.distance_to_point(position)
                if dist < min_distance:
                    min_distance = dist
                    closest_road = road
                    closest_lane = lane
        
        if closest_lane is not None:
            features['lane'] = closest_lane
            features['speed_limit'] = closest_lane.speed_limit
            features['road_type'] = closest_road.road_type if closest_road else None
            
            # Calculate curvature (simplified - just direction change)
            lane_start = closest_lane.start_pos
            lane_end = closest_lane.end_pos
            lane_vec = lane_end - lane_start
            if lane_vec.magnitude() > 0:
                features['curvature'] = 0.0  # Straight road for now
        
        # Find nearest intersection
        for intersection in self.intersections.values():
            dist = position.distance_to(intersection.position)
            if dist < features['distance_to_intersection']:
                features['distance_to_intersection'] = dist
                
                # Get traffic light state for this road
                if closest_road is not None:
                    features['traffic_light_state'] = intersection.get_light_state(
                        closest_road.id
                    )
        
        return features
    
    def get_nearby_vehicles(
        self,
        position: Vector2D,
        radius: float
    ) -> List[Vehicle]:
        """
        Get vehicles within a radius of a position.
        
        Args:
            position: Center position
            radius: Search radius
            
        Returns:
            List of vehicles within radius
        """
        nearby = []
        for vehicle in self.vehicles:
            if vehicle.position.distance_to(position) <= radius:
                nearby.append(vehicle)
        return nearby
    
    def get_nearby_pedestrians(
        self,
        position: Vector2D,
        radius: float
    ) -> List[Pedestrian]:
        """
        Get pedestrians within a radius of a position.
        
        Args:
            position: Center position
            radius: Search radius
            
        Returns:
            List of pedestrians within radius
        """
        nearby = []
        for pedestrian in self.pedestrians:
            if pedestrian.position.distance_to(position) <= radius:
                nearby.append(pedestrian)
        return nearby
    
    def get_nearby_obstacles(
        self,
        position: Vector2D,
        radius: float
    ) -> List[Tuple[str, Any]]:
        """
        Get all obstacles within a radius.
        
        Args:
            position: Center position
            radius: Search radius
            
        Returns:
            List of (type, object) tuples for obstacles
        """
        obstacles = []
        
        # Buildings
        for building in self.buildings.values():
            if building.position.distance_to(position) <= radius:
                obstacles.append(('building', building))
        
        # Trees
        for tree in self.trees.values():
            if tree.position.distance_to(position) <= radius:
                obstacles.append(('tree', tree))
        
        # Construction zones
        for zone in self.construction_zones.values():
            if zone.position.distance_to(position) <= radius:
                obstacles.append(('construction', zone))
        
        # Other vehicles
        for vehicle in self.vehicles:
            if vehicle.position.distance_to(position) <= radius:
                obstacles.append(('vehicle', vehicle))
        
        return obstacles
    
    def world_to_screen(self, position: Vector2D) -> Tuple[int, int]:
        """
        Convert world coordinates to screen coordinates.
        
        Args:
            position: World position
            
        Returns:
            Screen coordinates (x, y)
        """
        screen_x = int((position.x + self.offset.x) * self.scale)
        screen_y = int((position.y + self.offset.y) * self.scale)
        return (screen_x, screen_y)
    
    def screen_to_world(self, screen_pos: Tuple[int, int]) -> Vector2D:
        """
        Convert screen coordinates to world coordinates.
        
        Args:
            screen_pos: Screen position (x, y)
            
        Returns:
            World position
        """
        world_x = screen_pos[0] / self.scale - self.offset.x
        world_y = screen_pos[1] / self.scale - self.offset.y
        return Vector2D(world_x, world_y)


    # ======================================================================
    # Rendering Methods
    # ======================================================================
    
    def render(self, surface: Surface, camera_pos: Optional[Vector2D] = None):
        """
        Render the world to a PyGame surface.
        
        Args:
            surface: PyGame surface to render to
            camera_pos: Camera position for offset (optional)
        """
        if camera_pos is not None:
            self.offset = Vector2D(
                surface.get_width() / (2 * self.scale) - camera_pos.x,
                surface.get_height() / (2 * self.scale) - camera_pos.y
            )
        
        # Clear surface with background color based on time
        bg_color = self._get_background_color()
        surface.fill(bg_color)
        
        # Render in order: ground -> roads -> markings -> objects -> vehicles -> pedestrians
        self._render_ground(surface)
        self._render_roads(surface)
        self._render_lane_markings(surface)
        self._render_crosswalks(surface)
        self._render_parking_spots(surface)
        self._render_buildings(surface)
        self._render_trees(surface)
        self._render_traffic_signs(surface)
        self._render_construction_zones(surface)
        self._render_traffic_lights(surface)
        self._render_vehicles(surface)
        self._render_pedestrians(surface)
        
        # Render weather overlay
        self._render_weather_overlay(surface)
    
    def _get_background_color(self) -> Tuple[int, int, int]:
        """Get background color based on time of day."""
        colors = {
            TimeOfDay.DAWN: (255, 200, 150),
            TimeOfDay.DAY: (135, 206, 235),
            TimeOfDay.DUSK: (255, 150, 100),
            TimeOfDay.NIGHT: (20, 20, 40)
        }
        return colors.get(self.time_of_day, (135, 206, 235))
    
    def _render_ground(self, surface: Surface):
        """Render ground/grass areas."""
        # Render grass patches between roads
        grass_color = COLORS['grass']
        
        # Simple ground rendering - fill areas not covered by roads
        for x in range(-int(self.width / 2), int(self.width / 2), 100):
            for y in range(-int(self.height / 2), int(self.height / 2), 100):
                pos = Vector2D(x, y)
                screen_pos = self.world_to_screen(pos)
                pygame.draw.rect(
                    surface, grass_color,
                    (screen_pos[0], screen_pos[1], int(100 * self.scale), int(100 * self.scale))
                )
    
    def _render_roads(self, surface: Surface):
        """Render road surfaces."""
        road_color = COLORS['road_wet'] if self.road_condition == RoadCondition.WET else COLORS['road']
        if self.road_condition == RoadCondition.ICY:
            road_color = COLORS['road_icy']
        
        for road in self.roads.values():
            # Calculate road width
            road_width = road.get_total_width()
            
            # Get perpendicular direction
            direction = (road.end - road.start).normalized()
            perp = direction.rotate(math.pi / 2)
            
            # Calculate corners
            half_width = road_width / 2
            p1 = road.start + perp * half_width
            p2 = road.end + perp * half_width
            p3 = road.end - perp * half_width
            p4 = road.start - perp * half_width
            
            # Convert to screen coordinates
            points = [
                self.world_to_screen(p1),
                self.world_to_screen(p2),
                self.world_to_screen(p3),
                self.world_to_screen(p4)
            ]
            
            # Draw road
            pygame.draw.polygon(surface, road_color, points)
            
            # Draw sidewalks
            if road.has_sidewalk:
                sidewalk_color = COLORS['sidewalk']
                sidewalk_offset = half_width + road.sidewalk_width
                
                s1 = road.start + perp * sidewalk_offset
                s2 = road.end + perp * sidewalk_offset
                s3 = road.end + perp * half_width
                s4 = road.start + perp * half_width
                
                sidewalk_points = [
                    self.world_to_screen(s1),
                    self.world_to_screen(s2),
                    self.world_to_screen(s3),
                    self.world_to_screen(s4)
                ]
                pygame.draw.polygon(surface, sidewalk_color, sidewalk_points)
                
                # Other side
                s1 = road.start - perp * sidewalk_offset
                s2 = road.end - perp * sidewalk_offset
                s3 = road.end - perp * half_width
                s4 = road.start - perp * half_width
                
                sidewalk_points = [
                    self.world_to_screen(s1),
                    self.world_to_screen(s2),
                    self.world_to_screen(s3),
                    self.world_to_screen(s4)
                ]
                pygame.draw.polygon(surface, sidewalk_color, sidewalk_points)
    
    def _render_lane_markings(self, surface: Surface):
        """Render lane markings."""
        white = COLORS['lane_marking']
        yellow = COLORS['lane_marking_yellow']
        
        for road in self.roads.values():
            direction = (road.end - road.start).normalized()
            perp = direction.rotate(math.pi / 2)
            
            # Center line (yellow, double for two-way)
            if road.num_lanes >= 2:
                offset1 = perp * 0.15
                offset2 = perp * -0.15
                
                start1 = road.start + offset1
                end1 = road.end + offset1
                start2 = road.start + offset2
                end2 = road.end + offset2
                
                self._draw_dashed_line(surface, yellow, start1, end1, 3)
                self._draw_dashed_line(surface, yellow, start2, end2, 3)
            
            # Lane dividers (white)
            for i in range(1, road.num_lanes // 2):
                offset = perp * (i * road.lane_width)
                
                start1 = road.start + offset
                end1 = road.end + offset
                start2 = road.start - offset
                end2 = road.end - offset
                
                self._draw_dashed_line(surface, white, start1, end1, 2)
                self._draw_dashed_line(surface, white, start2, end2, 2)
            
            # Edge lines (solid white)
            edge_offset = perp * (road.num_lanes * road.lane_width / 2)
            
            pygame.draw.line(
                surface, white,
                self.world_to_screen(road.start + edge_offset),
                self.world_to_screen(road.end + edge_offset), 2
            )
            pygame.draw.line(
                surface, white,
                self.world_to_screen(road.start - edge_offset),
                self.world_to_screen(road.end - edge_offset), 2
            )
    
    def _draw_dashed_line(
        self,
        surface: Surface,
        color: Tuple[int, int, int],
        start: Vector2D,
        end: Vector2D,
        width: int,
        dash_length: float = 3.0,
        gap_length: float = 3.0
    ):
        """Draw a dashed line."""
        total_length = (end - start).magnitude()
        direction = (end - start).normalized()
        
        current_dist = 0.0
        drawing = True
        
        while current_dist < total_length:
            segment_length = dash_length if drawing else gap_length
            segment_length = min(segment_length, total_length - current_dist)
            
            if drawing:
                seg_start = start + direction * current_dist
                seg_end = start + direction * (current_dist + segment_length)
                pygame.draw.line(
                    surface, color,
                    self.world_to_screen(seg_start),
                    self.world_to_screen(seg_end), width
                )
            
            current_dist += segment_length
            drawing = not drawing
    
    def _render_crosswalks(self, surface: Surface):
        """Render crosswalks."""
        color = COLORS['crosswalk']
        
        for crosswalk in self.crosswalks.values():
            direction = (crosswalk.end - crosswalk.start).normalized()
            perp = direction.rotate(math.pi / 2) * (crosswalk.width / 2)
            
            # Draw zebra stripes
            num_stripes = 5
            for i in range(num_stripes):
                t = i / (num_stripes - 1)
                stripe_center = crosswalk.start + (crosswalk.end - crosswalk.start) * t
                
                p1 = stripe_center + perp
                p2 = stripe_center - perp
                
                pygame.draw.line(
                    surface, color,
                    self.world_to_screen(p1),
                    self.world_to_screen(p2), 3
                )
    
    def _render_parking_spots(self, surface: Surface):
        """Render parking spots."""
        line_color = COLORS['parking_lines']
        occupied_color = (100, 100, 100)
        
        for spot in self.parking_spots.values():
            direction = Vector2D(math.cos(spot.heading), math.sin(spot.heading))
            perp = direction.rotate(math.pi / 2)
            
            half_length = spot.length / 2
            half_width = spot.width / 2
            
            # Calculate corners
            p1 = spot.position + direction * half_length + perp * half_width
            p2 = spot.position + direction * half_length - perp * half_width
            p3 = spot.position - direction * half_length - perp * half_width
            p4 = spot.position - direction * half_length + perp * half_width
            
            points = [
                self.world_to_screen(p1),
                self.world_to_screen(p2),
                self.world_to_screen(p3),
                self.world_to_screen(p4)
            ]
            
            if spot.occupied:
                pygame.draw.polygon(surface, occupied_color, points)
            else:
                pygame.draw.polygon(surface, line_color, points, 2)
    
    def _render_buildings(self, surface: Surface):
        """Render buildings."""
        building_color = COLORS['building']
        window_color = COLORS['building_window']
        
        for building in self.buildings.values():
            corners = building.get_bounding_box().corners()
            points = [self.world_to_screen(c) for c in corners]
            
            # Draw building
            pygame.draw.polygon(surface, building_color, points)
            pygame.draw.polygon(surface, (60, 60, 70), points, 2)
            
            # Draw windows (simplified)
            center = self.world_to_screen(building.position)
            window_size = int(min(building.width, building.height) * self.scale / 8)
            
            # Night lighting effect
            if self.time_of_day == TimeOfDay.NIGHT:
                if random.random() < 0.3:  # Some windows lit
                    pygame.draw.rect(
                        surface, window_color,
                        (center[0] - window_size, center[1] - window_size, 
                         window_size * 2, window_size * 2)
                    )
    
    def _render_trees(self, surface: Surface):
        """Render trees."""
        trunk_color = COLORS['tree_trunk']
        foliage_color = COLORS['tree_foliage']
        
        for tree in self.trees.values():
            screen_pos = self.world_to_screen(tree.position)
            
            # Draw trunk
            trunk_radius = int(tree.trunk_radius * self.scale)
            pygame.draw.circle(surface, trunk_color, screen_pos, trunk_radius)
            
            # Draw foliage
            foliage_radius = int(tree.foliage_radius * self.scale)
            pygame.draw.circle(surface, foliage_color, screen_pos, foliage_radius)
            
            # Add detail
            pygame.draw.circle(surface, (20, 60, 30), screen_pos, foliage_radius // 2)
    
    def _render_traffic_signs(self, surface: Surface):
        """Render traffic signs."""
        bg_color = COLORS['sign_background']
        border_color = COLORS['sign_border']
        
        for sign in self.signs.values():
            screen_pos = self.world_to_screen(sign.position)
            size = int(3 * self.scale)  # 3 meters
            
            if sign.sign_type == "stop":
                # Octagonal stop sign
                points = []
                for i in range(8):
                    angle = i * math.pi / 4 + math.pi / 8
                    x = screen_pos[0] + size * math.cos(angle)
                    y = screen_pos[1] + size * math.sin(angle)
                    points.append((x, y))
                
                pygame.draw.polygon(surface, (200, 0, 0), points)
                pygame.draw.polygon(surface, border_color, points, 2)
                
            elif sign.sign_type == "yield":
                # Triangular yield sign
                points = [
                    (screen_pos[0], screen_pos[1] - size),
                    (screen_pos[0] + size, screen_pos[1] + size),
                    (screen_pos[0] - size, screen_pos[1] + size)
                ]
                
                pygame.draw.polygon(surface, (255, 255, 0), points)
                pygame.draw.polygon(surface, border_color, points, 2)
                
            elif sign.sign_type == "speed_limit":
                # Circular speed limit sign
                pygame.draw.circle(surface, bg_color, screen_pos, size)
                pygame.draw.circle(surface, (200, 0, 0), screen_pos, size, 3)
                pygame.draw.circle(surface, border_color, screen_pos, size, 1)
    
    def _render_construction_zones(self, surface: Surface):
        """Render construction zones with cones."""
        cone_color = COLORS['cone']
        cone_white = COLORS['cone_white']
        
        for zone in self.construction_zones.values():
            # Draw cones
            for cone_pos in zone.cones:
                screen_pos = self.world_to_screen(cone_pos)
                cone_size = int(0.5 * self.scale)
                
                # Cone base
                pygame.draw.circle(surface, cone_color, screen_pos, cone_size)
                # White stripe
                pygame.draw.circle(surface, cone_white, screen_pos, cone_size // 2)
                # Cone top
                pygame.draw.circle(surface, cone_color, 
                                   (screen_pos[0], screen_pos[1] - cone_size // 2), 
                                   cone_size // 3)
    
    def _render_traffic_lights(self, surface: Surface):
        """Render traffic lights at intersections."""
        box_color = COLORS['traffic_light_box']
        
        for intersection in self.intersections.values():
            for road_id, state in intersection.traffic_lights.items():
                if road_id in self.roads:
                    road = self.roads[road_id]
                    
                    # Position light near intersection
                    direction = (road.end - road.start).normalized()
                    light_pos = intersection.position - direction * 8
                    
                    screen_pos = self.world_to_screen(light_pos)
                    box_size = int(1.5 * self.scale)
                    
                    # Draw light box
                    pygame.draw.rect(
                        surface, box_color,
                        (screen_pos[0] - box_size // 2, screen_pos[1] - box_size * 1.5,
                         box_size, box_size * 3)
                    )
                    
                    # Draw lights
                    light_radius = box_size // 3
                    
                    # Red light (top)
                    red_color = COLORS['traffic_light_red'] if state == TrafficLightState.RED else (50, 0, 0)
                    pygame.draw.circle(
                        surface, red_color,
                        (screen_pos[0], screen_pos[1] - box_size), light_radius
                    )
                    
                    # Yellow light (middle)
                    yellow_color = COLORS['traffic_light_yellow'] if state == TrafficLightState.YELLOW else (50, 50, 0)
                    pygame.draw.circle(
                        surface, yellow_color,
                        (screen_pos[0], screen_pos[1]), light_radius
                    )
                    
                    # Green light (bottom)
                    green_color = COLORS['traffic_light_green'] if state == TrafficLightState.GREEN else (0, 50, 0)
                    pygame.draw.circle(
                        surface, green_color,
                        (screen_pos[0], screen_pos[1] + box_size), light_radius
                    )
    
    def _render_vehicles(self, surface: Surface):
        """Render vehicles."""
        for vehicle in self.vehicles:
            # Get vehicle corners
            corners = vehicle.get_bounding_box().corners()
            points = [self.world_to_screen(c) for c in corners]
            
            # Draw vehicle body
            pygame.draw.polygon(surface, vehicle.color, points)
            pygame.draw.polygon(surface, (50, 50, 50), points, 2)
            
            # Draw headlights if on
            if vehicle.headlights_on:
                direction = Vector2D(math.cos(vehicle.heading), math.sin(vehicle.heading))
                headlight_pos = vehicle.position + direction * (vehicle.length / 2)
                screen_pos = self.world_to_screen(headlight_pos)
                
                # Headlight glow
                glow_radius = int(10 * self.scale)
                glow_surface = pygame.Surface((glow_radius * 2, glow_radius * 2), pygame.SRCALPHA)
                pygame.draw.circle(glow_surface, (255, 255, 200, 100), 
                                   (glow_radius, glow_radius), glow_radius)
                surface.blit(glow_surface, 
                            (screen_pos[0] - glow_radius, screen_pos[1] - glow_radius))
            
            # Draw taillights
            tail_pos = vehicle.position - direction * (vehicle.length / 2)
            tail_screen = self.world_to_screen(tail_pos)
            pygame.draw.circle(surface, COLORS['taillight'], tail_screen, 3)
    
    def _render_pedestrians(self, surface: Surface):
        """Render pedestrians."""
        color = COLORS['pedestrian']
        
        for pedestrian in self.pedestrians:
            screen_pos = self.world_to_screen(pedestrian.position)
            radius = int(0.4 * self.scale)  # 0.4m radius
            
            # Draw body
            pygame.draw.circle(surface, color, screen_pos, radius)
            
            # Draw head
            head_pos = (screen_pos[0], screen_pos[1] - radius * 2)
            pygame.draw.circle(surface, color, head_pos, radius // 2)
            
            # Jaywalking indicator
            if pedestrian.is_jaywalking:
                pygame.draw.circle(surface, (255, 0, 0), screen_pos, radius + 2, 2)
    
    def _render_weather_overlay(self, surface: Surface):
        """Render weather effects overlay."""
        if self.weather == Weather.RAIN:
            self._render_rain(surface)
        elif self.weather == Weather.SNOW:
            self._render_snow(surface)
        elif self.weather == Weather.FOG:
            self._render_fog(surface)
    
    def _render_rain(self, surface: Surface):
        """Render rain effect."""
        # Draw random rain streaks
        rain_color = (150, 150, 200, 100)
        width, height = surface.get_size()
        
        for _ in range(100):
            x = random.randint(0, width)
            y = random.randint(0, height)
            length = random.randint(10, 30)
            
            pygame.draw.line(surface, (150, 150, 200), 
                           (x, y), (x - 5, y + length), 1)
    
    def _render_snow(self, surface: Surface):
        """Render snow effect."""
        width, height = surface.get_size()
        
        for _ in range(50):
            x = random.randint(0, width)
            y = random.randint(0, height)
            size = random.randint(2, 5)
            
            pygame.draw.circle(surface, (255, 255, 255), (x, y), size)
    
    def _render_fog(self, surface: Surface):
        """Render fog effect."""
        width, height = surface.get_size()
        
        # Create fog overlay
        fog_surface = pygame.Surface((width, height), pygame.SRCALPHA)
        fog_surface.fill((200, 200, 200, 100))
        surface.blit(fog_surface, (0, 0))


    # ======================================================================
    # Utility Methods
    # ======================================================================
    
    def get_state(self) -> Dict[str, Any]:
        """
        Get current world state as a dictionary.
        
        Returns:
            Dictionary containing world state information
        """
        return {
            'simulation_time': self.simulation_time,
            'num_vehicles': len(self.vehicles),
            'num_pedestrians': len(self.pedestrians),
            'num_roads': len(self.roads),
            'num_intersections': len(self.intersections),
            'weather': self.weather.name,
            'time_of_day': self.time_of_day.name,
            'road_condition': self.road_condition.name,
            'friction_coefficient': self.get_friction_coefficient(),
            'visibility': self.get_visibility(),
            'traffic_density': self.traffic_density.name
        }
    
    def set_traffic_density(self, density: TrafficDensity):
        """
        Set the traffic density level.
        
        Args:
            density: New traffic density level
        """
        self.traffic_density = density
    
    def add_vehicle(
        self,
        position: Vector2D,
        velocity: Vector2D,
        vehicle_type: VehicleType = VehicleType.SEDAN
    ) -> Vehicle:
        """
        Add a vehicle to the world.
        
        Args:
            position: Initial position
            velocity: Initial velocity
            vehicle_type: Type of vehicle
            
        Returns:
            The created vehicle
        """
        vehicle = Vehicle(
            id=self._get_next_id(),
            position=position,
            velocity=velocity,
            vehicle_type=vehicle_type,
            heading=math.atan2(velocity.y, velocity.x),
            headlights_on=self.time_of_day in [TimeOfDay.DUSK, TimeOfDay.NIGHT]
        )
        
        self.vehicles.append(vehicle)
        return vehicle
    
    def add_pedestrian(
        self,
        position: Vector2D,
        target: Vector2D,
        is_jaywalking: bool = False
    ) -> Pedestrian:
        """
        Add a pedestrian to the world.
        
        Args:
            position: Initial position
            target: Target position to walk to
            is_jaywalking: Whether pedestrian is jaywalking
            
        Returns:
            The created pedestrian
        """
        pedestrian = Pedestrian(
            id=self._get_next_id(),
            position=position,
            velocity=Vector2D(0, 0),
            target_position=target,
            is_crossing=True,
            is_jaywalking=is_jaywalking,
            state="waiting"
        )
        
        self.pedestrians.append(pedestrian)
        return pedestrian
    
    def remove_vehicle(self, vehicle_id: int) -> bool:
        """
        Remove a vehicle from the world.
        
        Args:
            vehicle_id: ID of vehicle to remove
            
        Returns:
            True if vehicle was removed, False if not found
        """
        for vehicle in self.vehicles:
            if vehicle.id == vehicle_id:
                self.vehicles.remove(vehicle)
                return True
        return False
    
    def remove_pedestrian(self, pedestrian_id: int) -> bool:
        """
        Remove a pedestrian from the world.
        
        Args:
            pedestrian_id: ID of pedestrian to remove
            
        Returns:
            True if pedestrian was removed, False if not found
        """
        for pedestrian in self.pedestrians:
            if pedestrian.id == pedestrian_id:
                self.pedestrians.remove(pedestrian)
                return True
        return False
    
    def get_vehicle_by_id(self, vehicle_id: int) -> Optional[Vehicle]:
        """
        Get a vehicle by its ID.
        
        Args:
            vehicle_id: Vehicle ID
            
        Returns:
            Vehicle if found, None otherwise
        """
        for vehicle in self.vehicles:
            if vehicle.id == vehicle_id:
                return vehicle
        return None
    
    def get_pedestrian_by_id(self, pedestrian_id: int) -> Optional[Pedestrian]:
        """
        Get a pedestrian by its ID.
        
        Args:
            pedestrian_id: Pedestrian ID
            
        Returns:
            Pedestrian if found, None otherwise
        """
        for pedestrian in self.pedestrians:
            if pedestrian.id == pedestrian_id:
                return pedestrian
        return None
    
    def find_path(
        self,
        start: Vector2D,
        goal: Vector2D
    ) -> List[Vector2D]:
        """
        Find a path from start to goal using road network.
        
        Args:
            start: Start position
            goal: Goal position
            
        Returns:
            List of waypoints forming the path
        """
        # Simplified pathfinding - find closest road points
        path = [start]
        
        # Find closest road to start
        closest_start = None
        min_dist = float('inf')
        for road in self.roads.values():
            for lane in road.lanes:
                dist = lane.distance_to_point(start)
                if dist < min_dist:
                    min_dist = dist
                    closest_start = lane.start_pos
        
        # Find closest road to goal
        closest_goal = None
        min_dist = float('inf')
        for road in self.roads.values():
            for lane in road.lanes:
                dist = lane.distance_to_point(goal)
                if dist < min_dist:
                    min_dist = dist
                    closest_goal = lane.end_pos
        
        if closest_start is not None:
            path.append(closest_start)
        
        if closest_goal is not None:
            path.append(closest_goal)
        
        path.append(goal)
        
        return path
    
    def is_valid_position(self, position: Vector2D, radius: float = 1.0) -> bool:
        """
        Check if a position is valid (not inside obstacles).
        
        Args:
            position: Position to check
            radius: Radius around position to check
            
        Returns:
            True if position is valid
        """
        # Check buildings
        for building in self.buildings.values():
            if building.position.distance_to(position) < radius + max(building.width, building.height) / 2:
                return False
        
        # Check trees
        for tree in self.trees.values():
            if tree.position.distance_to(position) < radius + tree.foliage_radius:
                return False
        
        return True
    
    def get_random_road_position(self) -> Optional[Vector2D]:
        """
        Get a random position on a road.
        
        Returns:
            Random road position or None if no roads
        """
        if not self.roads:
            return None
        
        road = random.choice(list(self.roads.values()))
        t = random.uniform(0, 1)
        return road.start + (road.end - road.start) * t
    
    def get_random_valid_position(self, min_dist_from_roads: float = 5.0) -> Vector2D:
        """
        Get a random valid position not on roads.
        
        Args:
            min_dist_from_roads: Minimum distance from roads
            
        Returns:
            Random valid position
        """
        max_attempts = 100
        
        for _ in range(max_attempts):
            position = Vector2D(
                random.uniform(-self.width / 2, self.width / 2),
                random.uniform(-self.height / 2, self.height / 2)
            )
            
            # Check distance from roads
            on_road = False
            for road in self.roads.values():
                if road.get_lane_at_position(position) is not None:
                    on_road = True
                    break
            
            if not on_road and self.is_valid_position(position):
                return position
        
        # Fallback to center
        return Vector2D(0, 0)
    
    def export_to_dict(self) -> Dict[str, Any]:
        """
        Export world to dictionary for serialization.
        
        Returns:
            Dictionary containing world data
        """
        return {
            'width': self.width,
            'height': self.height,
            'seed': self.seed,
            'weather': self.weather.name,
            'time_of_day': self.time_of_day.name,
            'road_condition': self.road_condition.name,
            'traffic_density': self.traffic_density.name,
            'roads': [
                {
                    'id': r.id,
                    'start': (r.start.x, r.start.y),
                    'end': (r.end.x, r.end.y),
                    'num_lanes': r.num_lanes,
                    'road_type': r.road_type
                }
                for r in self.roads.values()
            ],
            'intersections': [
                {
                    'id': i.id,
                    'position': (i.position.x, i.position.y),
                    'connected_roads': i.connected_roads
                }
                for i in self.intersections.values()
            ],
            'buildings': [
                {
                    'id': b.id,
                    'position': (b.position.x, b.position.y),
                    'width': b.width,
                    'height': b.height,
                    'rotation': b.rotation
                }
                for b in self.buildings.values()
            ],
            'trees': [
                {
                    'id': t.id,
                    'position': (t.position.x, t.position.y),
                    'foliage_radius': t.foliage_radius
                }
                for t in self.trees.values()
            ]
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WorldBuilder':
        """
        Create WorldBuilder from dictionary.
        
        Args:
            data: Dictionary containing world data
            
        Returns:
            Reconstructed WorldBuilder instance
        """
        world = cls(
            width=data.get('width', 2000.0),
            height=data.get('height', 2000.0),
            seed=data.get('seed'),
            traffic_density=TrafficDensity[data.get('traffic_density', 'MEDIUM')]
        )
        
        # Restore environmental conditions
        world.weather = Weather[data.get('weather', 'CLEAR')]
        world.time_of_day = TimeOfDay[data.get('time_of_day', 'DAY')]
        world.road_condition = RoadCondition[data.get('road_condition', 'DRY')]
        
        # Regenerate city
        if world.seed is not None:
            world.generate_city(world.seed)
        
        return world


# =============================================================================
# Helper Functions
# =============================================================================

def create_default_world(seed: int = 42) -> WorldBuilder:
    """
    Create a default world with standard configuration.
    
    Args:
        seed: Random seed for reproducibility
        
    Returns:
        Configured WorldBuilder instance
    """
    world = WorldBuilder(
        width=2000.0,
        height=2000.0,
        seed=seed,
        traffic_density=TrafficDensity.MEDIUM
    )
    
    world.generate_city(seed, block_size=200.0, num_blocks=5)
    
    return world


def create_highway_world(seed: int = 42) -> WorldBuilder:
    """
    Create a world focused on highway driving.
    
    Args:
        seed: Random seed for reproducibility
        
    Returns:
        Configured WorldBuilder instance with highway focus
    """
    world = WorldBuilder(
        width=5000.0,
        height=1000.0,
        seed=seed,
        traffic_density=TrafficDensity.HIGH
    )
    
    # Generate simple highway
    highway = Road(
        id=world._get_next_id(),
        start=Vector2D(-2500, 0),
        end=Vector2D(2500, 0),
        num_lanes=6,
        lane_width=3.5,
        road_type="highway"
    )
    world.roads[highway.id] = highway
    
    # Add on/off ramps
    for x in [-1000, 0, 1000]:
        ramp = Road(
            id=world._get_next_id(),
            start=Vector2D(x, 0),
            end=Vector2D(x + 200, 200),
            num_lanes=1,
            road_type="ramp"
        )
        world.roads[ramp.id] = ramp
    
    return world


def create_urban_world(seed: int = 42) -> WorldBuilder:
    """
    Create a dense urban world.
    
    Args:
        seed: Random seed for reproducibility
        
    Returns:
        Configured WorldBuilder instance with urban focus
    """
    world = WorldBuilder(
        width=1500.0,
        height=1500.0,
        seed=seed,
        traffic_density=TrafficDensity.HIGH
    )
    
    world.generate_city(seed, block_size=100.0, num_blocks=8)
    
    return world


# =============================================================================
# Main Entry Point for Testing
# =============================================================================

if __name__ == "__main__":
    # Test the WorldBuilder
    print("=" * 60)
    print("SYNAPSCAPE WorldBuilder - 'Mapping the Neural Road'")
    print("=" * 60)
    
    # Create world
    world = create_default_world(seed=42)
    
    # Print world info
    state = world.get_state()
    print("\nWorld State:")
    for key, value in state.items():
        print(f"  {key}: {value}")
    
    # Simulate a few steps
    print("\nSimulating 10 steps...")
    for i in range(10):
        world.step(0.1)
        print(f"  Step {i+1}: {len(world.vehicles)} vehicles, {len(world.pedestrians)} pedestrians")
    
    # Test road features
    test_pos = Vector2D(0, 0)
    features = world.get_road_features(test_pos)
    print(f"\nRoad features at {test_pos.to_tuple()}:")
    for key, value in features.items():
        print(f"  {key}: {value}")
    
    print("\nWorldBuilder test complete!")
    print("=" * 60)
