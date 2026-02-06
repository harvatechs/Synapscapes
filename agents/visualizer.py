"""
SYNAPSCAPE Visualizer - "Mapping the Neural Road"

Tesla-style dashboard for neural network-based autonomous driving visualization.
Provides real-time BEV visualization, camera feeds, vehicle status, and performance metrics.

Author: SYNAPSCAPE Team
Version: 1.0.0
"""

import pygame
import numpy as np
import math
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum, auto
from collections import deque
import time


# =============================================================================
# Color Palette - Tesla Dark Theme with Neon Accents
# =============================================================================

class Colors:
    """Tesla-style color palette with neon accents."""
    # Background
    BG_DARK = (10, 10, 15)
    BG_PANEL = (20, 20, 30)
    BG_GLASS = (30, 30, 45, 180)
    
    # Neon Accents
    CYAN = (0, 212, 255)
    CYAN_DIM = (0, 150, 180)
    MAGENTA = (255, 0, 255)
    MAGENTA_DIM = (180, 0, 180)
    
    # Status Colors
    GREEN = (0, 255, 128)
    YELLOW = (255, 220, 0)
    RED = (255, 50, 50)
    ORANGE = (255, 150, 0)
    
    # Grayscale
    WHITE = (255, 255, 255)
    GRAY_LIGHT = (200, 200, 200)
    GRAY = (128, 128, 128)
    GRAY_DARK = (60, 60, 70)
    BLACK = (0, 0, 0)
    
    # Object Type Colors
    VEHICLE = (0, 212, 255)
    PEDESTRIAN = (255, 0, 255)
    CYCLIST = (255, 220, 0)
    TRAFFIC_LIGHT_RED = (255, 50, 50)
    TRAFFIC_LIGHT_YELLOW = (255, 220, 0)
    TRAFFIC_LIGHT_GREEN = (0, 255, 128)
    LANE = (100, 100, 120)
    ROAD_BOUNDARY = (150, 150, 150)


# =============================================================================
# Enums and Data Classes
# =============================================================================

class DriveMode(Enum):
    """Vehicle drive modes."""
    MANUAL = auto()
    AUTO = auto()
    TRAINING = auto()
    EMERGENCY = auto()


class ADASFeature(Enum):
    """ADAS feature states."""
    TACC = "TACC"  # Traffic-Aware Cruise Control
    LKA = "LKA"    # Lane Keep Assist
    AEB = "AEB"    # Automatic Emergency Braking
    BSD = "BSD"    # Blind Spot Detection
    AP = "AP"      # Autopilot


@dataclass
class VehicleState:
    """Vehicle state data."""
    speed: float = 0.0  # m/s
    steering_angle: float = 0.0  # degrees
    accelerator: float = 0.0  # 0-1
    brake: float = 0.0  # 0-1
    gear: str = "D"
    turn_signal: str = "off"  # off, left, right, hazard
    headlights: bool = False
    wipers: bool = False
    drive_mode: DriveMode = DriveMode.MANUAL
    adas_active: Dict[ADASFeature, bool] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class DetectedObject:
    """Detected object in perception."""
    id: int
    class_name: str
    confidence: float
    bbox_2d: Tuple[int, int, int, int]  # x1, y1, x2, y2
    bbox_3d: Optional[np.ndarray] = None  # 8x3 corners
    position: Optional[np.ndarray] = None  # 3D position
    velocity: Optional[np.ndarray] = None
    trajectory: Optional[List[np.ndarray]] = None


@dataclass
class BEVData:
    """Bird's Eye View data."""
    ego_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ego_orientation: float = 0.0  # yaw angle in radians
    objects: List[DetectedObject] = field(default_factory=list)
    lane_markings: List[np.ndarray] = field(default_factory=list)
    road_boundaries: List[np.ndarray] = field(default_factory=list)
    traffic_lights: List[Dict[str, Any]] = field(default_factory=list)
    predicted_trajectory: Optional[np.ndarray] = None
    grid_resolution: float = 0.5  # meters per grid cell
    view_range: float = 80.0  # meters


@dataclass
class PerceptionData:
    """Perception system output."""
    camera_detections: Dict[str, List[DetectedObject]] = field(default_factory=dict)
    lidar_points: Optional[np.ndarray] = None
    lane_lines: List[np.ndarray] = field(default_factory=list)
    drivable_area: Optional[np.ndarray] = None


@dataclass
class PredictionData:
    """Prediction system output."""
    object_trajectories: Dict[int, List[np.ndarray]] = field(default_factory=dict)
    ego_trajectory: Optional[np.ndarray] = None
    collision_risks: Dict[int, float] = field(default_factory=dict)
    intention_probs: Dict[int, Dict[str, float]] = field(default_factory=dict)


@dataclass
class PerformanceMetrics:
    """System performance metrics."""
    fps: float = 60.0
    inference_time_ms: float = 0.0
    episode_reward: float = 0.0
    safety_score: float = 100.0
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    gpu_usage: Optional[float] = None


# =============================================================================
# SYNAPSCAPE Visualizer Class
# =============================================================================

class Visualizer:
    """
    Tesla-style dashboard visualizer for SYNAPSCAPE autonomous driving system.
    
    Features:
    - 1920x1080 main dashboard layout
    - Glass morphism UI effects
    - 3D BEV visualization
    - Multi-camera feed display
    - Real-time vehicle status
    - Performance metrics
    
    Args:
        screen_width: Screen width in pixels (default: 1920)
        screen_height: Screen height in pixels (default: 1080)
        fullscreen: Whether to use fullscreen mode
    """
    
    def __init__(
        self,
        screen_width: int = 1920,
        screen_height: int = 1080,
        fullscreen: bool = False
    ):
        """Initialize the visualizer."""
        pygame.init()
        pygame.font.init()
        
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.fullscreen = fullscreen
        
        # Initialize display
        if fullscreen:
            self.screen = pygame.display.set_mode(
                (screen_width, screen_height),
                pygame.FULLSCREEN | pygame.DOUBLEBUF
            )
        else:
            self.screen = pygame.display.set_mode(
                (screen_width, screen_height),
                pygame.RESIZABLE | pygame.DOUBLEBUF
            )
        
        pygame.display.set_caption("SYNAPSCAPE - Mapping the Neural Road")
        
        # Clock for FPS control
        self.clock = pygame.time.Clock()
        self.target_fps = 60
        
        # Fonts
        self._init_fonts()
        
        # Layout configuration
        self._init_layout()
        
        # Animation state
        self.animation_time = 0.0
        self.pulse_phase = 0.0
        
        # FPS history for smoothing
        self.fps_history = deque(maxlen=30)
        
        # Camera selection state
        self.selected_camera: Optional[str] = None
        
        # Pre-rendered surfaces for optimization
        self._glass_surfaces: Dict[Tuple[int, int], pygame.Surface] = {}
        self._grid_surface: Optional[pygame.Surface] = None
        
        # BEV transformation cache
        self._bev_scale = 6.0  # pixels per meter
        self._bev_offset = np.array([0.0, 0.0])
        
    def _init_fonts(self) -> None:
        """Initialize fonts for different UI elements."""
        # Try to use system fonts, fall back to default
        try:
            self.font_large = pygame.font.Font(None, 48)
            self.font_medium = pygame.font.Font(None, 36)
            self.font_small = pygame.font.Font(None, 24)
            self.font_tiny = pygame.font.Font(None, 18)
        except:
            self.font_large = pygame.font.SysFont("arial", 48)
            self.font_medium = pygame.font.SysFont("arial", 36)
            self.font_small = pygame.font.SysFont("arial", 24)
            self.font_tiny = pygame.font.SysFont("arial", 18)
    
    def _init_layout(self) -> None:
        """Initialize dashboard layout rectangles."""
        # Main layout areas
        margin = 10
        
        # Left panel - Camera feeds (400px wide)
        self.left_panel_rect = pygame.Rect(
            margin, margin,
            400, self.screen_height - 2 * margin - 80
        )
        
        # Center - BEV visualization (800x600)
        bev_width = 800
        bev_height = 600
        bev_x = (self.screen_width - bev_width) // 2
        bev_y = (self.screen_height - bev_height) // 2 - 40
        self.bev_rect = pygame.Rect(bev_x, bev_y, bev_width, bev_height)
        
        # Right panel - Vehicle status (400px wide)
        self.right_panel_rect = pygame.Rect(
            self.screen_width - 400 - margin, margin,
            400, self.screen_height - 2 * margin - 80
        )
        
        # Bottom control bar
        self.control_bar_rect = pygame.Rect(
            margin, self.screen_height - 80,
            self.screen_width - 2 * margin, 70
        )
        
        # Camera grid layout (8 cameras in 2x4 grid)
        self.camera_rects: Dict[str, pygame.Rect] = {}
        cam_margin = 5
        cam_width = (self.left_panel_rect.width - 3 * cam_margin) // 2
        cam_height = (self.left_panel_rect.height - 5 * cam_margin) // 4
        
        camera_positions = [
            ("front", 0, 0), ("front_right", 1, 0),
            ("right_front", 0, 1), ("right_rear", 1, 1),
            ("rear", 0, 2), ("rear_left", 1, 2),
            ("left_rear", 0, 3), ("left_front", 1, 3),
        ]
        
        for cam_id, col, row in camera_positions:
            self.camera_rects[cam_id] = pygame.Rect(
                self.left_panel_rect.x + col * (cam_width + cam_margin) + cam_margin,
                self.left_panel_rect.y + row * (cam_height + cam_margin) + cam_margin,
                cam_width, cam_height
            )
    
    def update(self, dt: float = 1/60) -> None:
        """
        Update animation state.
        
        Args:
            dt: Time delta in seconds
        """
        self.animation_time += dt
        self.pulse_phase = (math.sin(self.animation_time * 3) + 1) / 2
        
        # Update FPS history
        self.fps_history.append(self.clock.get_fps())
    
    def render_dashboard(
        self,
        surface: Optional[pygame.Surface] = None,
        vehicle_state: Optional[VehicleState] = None,
        perception: Optional[PerceptionData] = None,
        predictions: Optional[PredictionData] = None,
        bev: Optional[BEVData] = None,
        metrics: Optional[PerformanceMetrics] = None,
        camera_images: Optional[Dict[str, np.ndarray]] = None
    ) -> pygame.Surface:
        """
        Render the complete dashboard.
        
        Args:
            surface: Optional surface to render to (uses self.screen if None)
            vehicle_state: Current vehicle state
            perception: Perception system output
            predictions: Prediction system output
            bev: Bird's Eye View data
            metrics: Performance metrics
            camera_images: Dictionary of camera images
            
        Returns:
            Rendered surface
        """
        if surface is None:
            surface = self.screen
        
        # Clear background
        surface.fill(Colors.BG_DARK)
        
        # Draw main panels
        self.draw_glass_panel(surface, self.left_panel_rect)
        self.draw_glass_panel(surface, self.bev_rect)
        self.draw_glass_panel(surface, self.right_panel_rect)
        self.draw_glass_panel(surface, self.control_bar_rect)
        
        # Draw BEV visualization
        if bev:
            self.draw_bev(surface, self.bev_rect.center, bev)
        
        # Draw camera feeds
        if camera_images:
            for cam_id, image in camera_images.items():
                detections = perception.camera_detections.get(cam_id, []) if perception else []
                self.draw_camera_feed(surface, cam_id, image, detections)
        
        # Draw vehicle status
        if vehicle_state:
            self._draw_vehicle_status(surface, vehicle_state)
        
        # Draw performance metrics
        if metrics:
            self._draw_performance_metrics(surface, metrics)
        
        # Draw control bar
        self._draw_control_bar(surface, vehicle_state)
        
        # Draw title and branding
        self._draw_branding(surface)
        
        return surface
    
    def draw_bev(
        self,
        surface: pygame.Surface,
        center_pos: Tuple[int, int],
        bev_data: BEVData
    ) -> None:
        """
        Draw Bird's Eye View visualization.
        
        Args:
            surface: Surface to draw on
            center_pos: Center position (x, y) for BEV
            bev_data: BEV data containing objects, lanes, etc.
        """
        cx, cy = center_pos
        
        # Create clipping rect for BEV
        bev_clip = pygame.Rect(
            cx - self.bev_rect.width // 2 + 10,
            cy - self.bev_rect.height // 2 + 10,
            self.bev_rect.width - 20,
            self.bev_rect.height - 20
        )
        
        # Draw grid
        self._draw_bev_grid(surface, cx, cy, bev_data)
        
        # Draw lane markings
        self._draw_lane_markings(surface, cx, cy, bev_data)
        
        # Draw road boundaries
        self._draw_road_boundaries(surface, cx, cy, bev_data)
        
        # Draw traffic lights
        self._draw_traffic_lights(surface, cx, cy, bev_data)
        
        # Draw predicted trajectory
        if bev_data.predicted_trajectory is not None:
            self._draw_trajectory(
                surface, cx, cy, bev_data.predicted_trajectory,
                Colors.CYAN, width=3, dashed=False
            )
        
        # Draw detected objects
        for obj in bev_data.objects:
            self._draw_3d_bbox(surface, cx, cy, obj)
        
        # Draw ego vehicle
        self._draw_ego_vehicle(surface, cx, cy, bev_data)
    
    def _draw_bev_grid(
        self,
        surface: pygame.Surface,
        cx: int,
        cy: int,
        bev_data: BEVData
    ) -> None:
        """Draw BEV grid overlay with distance markers."""
        grid_spacing = 10.0  # meters
        max_range = bev_data.view_range
        
        # Calculate grid bounds
        grid_pixels = int(max_range * self._bev_scale)
        
        # Draw concentric circles for distance
        for dist in range(10, int(max_range) + 1, 10):
            radius = int(dist * self._bev_scale)
            alpha = int(80 * (1 - dist / max_range))
            color = (*Colors.GRAY_DARK[:3], alpha)
            
            # Create transparent surface for circle
            circle_surf = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(
                circle_surf, color,
                (radius, radius), radius, 1
            )
            surface.blit(circle_surf, (cx - radius, cy - radius))
            
            # Draw distance label
            label = self.font_tiny.render(f"{dist}m", True, Colors.GRAY)
            surface.blit(label, (cx + 5, cy - radius))
        
        # Draw radial lines
        for angle in range(0, 360, 30):
            rad = math.radians(angle)
            end_x = cx + int(grid_pixels * math.sin(rad))
            end_y = cy - int(grid_pixels * math.cos(rad))
            pygame.draw.line(
                surface, (*Colors.GRAY_DARK[:3], 40),
                (cx, cy), (end_x, end_y), 1
            )
    
    def _draw_lane_markings(
        self,
        surface: pygame.Surface,
        cx: int,
        cy: int,
        bev_data: BEVData
    ) -> None:
        """Draw lane markings on BEV."""
        for lane in bev_data.lane_markings:
            points = []
            for pt in lane:
                px = cx + int(pt[0] * self._bev_scale)
                py = cy - int(pt[1] * self._bev_scale)
                points.append((px, py))
            
            if len(points) >= 2:
                # Draw dashed lane marking
                self._draw_dashed_line(surface, Colors.LANE, points, 2, dash_length=10)
    
    def _draw_road_boundaries(
        self,
        surface: pygame.Surface,
        cx: int,
        cy: int,
        bev_data: BEVData
    ) -> None:
        """Draw road boundaries on BEV."""
        for boundary in bev_data.road_boundaries:
            points = []
            for pt in boundary:
                px = cx + int(pt[0] * self._bev_scale)
                py = cy - int(pt[1] * self._bev_scale)
                points.append((px, py))
            
            if len(points) >= 2:
                pygame.draw.lines(surface, Colors.ROAD_BOUNDARY, False, points, 3)
    
    def _draw_traffic_lights(
        self,
        surface: pygame.Surface,
        cx: int,
        cy: int,
        bev_data: BEVData
    ) -> None:
        """Draw traffic lights on BEV."""
        for tl in bev_data.traffic_lights:
            pos = tl.get("position", np.zeros(3))
            state = tl.get("state", "unknown")
            
            px = cx + int(pos[0] * self._bev_scale)
            py = cy - int(pos[1] * self._bev_scale)
            
            # Choose color based on state
            if state == "red":
                color = Colors.TRAFFIC_LIGHT_RED
            elif state == "yellow":
                color = Colors.TRAFFIC_LIGHT_YELLOW
            elif state == "green":
                color = Colors.TRAFFIC_LIGHT_GREEN
            else:
                color = Colors.GRAY
            
            # Draw traffic light with glow
            glow_radius = 15 + int(5 * self.pulse_phase)
            glow_surf = pygame.Surface((glow_radius * 2, glow_radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(
                glow_surf, (*color[:3], 50),
                (glow_radius, glow_radius), glow_radius
            )
            surface.blit(glow_surf, (px - glow_radius, py - glow_radius))
            
            pygame.draw.circle(surface, color, (px, py), 8)
            pygame.draw.circle(surface, Colors.WHITE, (px, py), 8, 2)
    
    def _draw_3d_bbox(
        self,
        surface: pygame.Surface,
        cx: int,
        cy: int,
        obj: DetectedObject
    ) -> None:
        """Draw 3D bounding box for detected object."""
        if obj.bbox_3d is None:
            return
        
        # Get color based on class
        color = self._get_object_color(obj.class_name)
        
        # Project 3D corners to 2D
        corners = obj.bbox_3d
        projected = []
        for corner in corners:
            px = cx + int(corner[0] * self._bev_scale)
            py = cy - int(corner[1] * self._bev_scale)
            projected.append((px, py))
        
        if len(projected) < 8:
            return
        
        # Define edges for 3D box (BEV view - only bottom face)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # Bottom face
            (4, 5), (5, 6), (6, 7), (7, 4),  # Top face
            (0, 4), (1, 5), (2, 6), (3, 7),  # Vertical edges
        ]
        
        for start_idx, end_idx in edges:
            pygame.draw.line(
                surface, color,
                projected[start_idx], projected[end_idx], 2
            )
        
        # Draw object trajectory if available
        if obj.trajectory:
            self._draw_trajectory(
                surface, cx, cy, np.array(obj.trajectory),
                color, width=2, dashed=True
            )
        
        # Draw label
        label_text = f"{obj.class_name} {obj.confidence:.2f}"
        label = self.font_tiny.render(label_text, True, color)
        label_pos = (projected[0][0], projected[0][1] - 15)
        surface.blit(label, label_pos)
    
    def _draw_ego_vehicle(
        self,
        surface: pygame.Surface,
        cx: int,
        cy: int,
        bev_data: BEVData
    ) -> None:
        """Draw ego vehicle at center of BEV."""
        # Vehicle dimensions (meters)
        length = 4.5
        width = 2.0
        
        # Calculate corners
        half_l = length / 2 * self._bev_scale
        half_w = width / 2 * self._bev_scale
        
        # Vehicle shape (arrow pointing forward)
        vehicle_points = [
            (cx, cy - half_l - 10),  # Front tip
            (cx - half_w, cy + half_l),  # Rear left
            (cx, cy + half_l - 10),  # Rear center
            (cx + half_w, cy + half_l),  # Rear right
        ]
        
        # Draw vehicle body with glow
        glow_surf = pygame.Surface((100, 100), pygame.SRCALPHA)
        pygame.draw.polygon(
            glow_surf, (*Colors.CYAN[:3], 30),
            [(p[0] - cx + 50, p[1] - cy + 50) for p in vehicle_points]
        )
        surface.blit(glow_surf, (cx - 50, cy - 50))
        
        # Draw vehicle body
        pygame.draw.polygon(surface, Colors.CYAN, vehicle_points)
        pygame.draw.polygon(surface, Colors.WHITE, vehicle_points, 2)
        
        # Draw orientation indicator
        orientation = bev_data.ego_orientation
        arrow_length = 30
        arrow_x = cx + int(arrow_length * math.sin(orientation))
        arrow_y = cy - int(arrow_length * math.cos(orientation))
        pygame.draw.line(surface, Colors.WHITE, (cx, cy), (arrow_x, arrow_y), 3)
    
    def _draw_trajectory(
        self,
        surface: pygame.Surface,
        cx: int,
        cy: int,
        trajectory: np.ndarray,
        color: Tuple[int, int, int],
        width: int = 2,
        dashed: bool = False
    ) -> None:
        """Draw trajectory curve."""
        if len(trajectory) < 2:
            return
        
        points = []
        for pt in trajectory:
            px = cx + int(pt[0] * self._bev_scale)
            py = cy - int(pt[1] * self._bev_scale)
            points.append((px, py))
        
        if dashed:
            self._draw_dashed_line(surface, color, points, width)
        else:
            pygame.draw.lines(surface, color, False, points, width)
    
    def _draw_dashed_line(
        self,
        surface: pygame.Surface,
        color: Tuple[int, int, int],
        points: List[Tuple[int, int]],
        width: int,
        dash_length: int = 10
    ) -> None:
        """Draw dashed line between points."""
        for i in range(len(points) - 1):
            start = points[i]
            end = points[i + 1]
            
            # Calculate segment length
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            length = math.sqrt(dx * dx + dy * dy)
            
            if length == 0:
                continue
            
            # Draw dashes
            num_dashes = int(length / (dash_length * 2))
            for d in range(num_dashes):
                t1 = (d * dash_length * 2) / length
                t2 = ((d * dash_length * 2) + dash_length) / length
                
                dash_start = (
                    int(start[0] + dx * t1),
                    int(start[1] + dy * t1)
                )
                dash_end = (
                    int(start[0] + dx * t2),
                    int(start[1] + dy * t2)
                )
                pygame.draw.line(surface, color, dash_start, dash_end, width)
    
    def _get_object_color(self, class_name: str) -> Tuple[int, int, int]:
        """Get color for object class."""
        class_colors = {
            "vehicle": Colors.VEHICLE,
            "car": Colors.VEHICLE,
            "truck": Colors.VEHICLE,
            "bus": Colors.VEHICLE,
            "pedestrian": Colors.PEDESTRIAN,
            "person": Colors.PEDESTRIAN,
            "cyclist": Colors.CYCLIST,
            "bicycle": Colors.CYCLIST,
            "motorcycle": Colors.CYCLIST,
        }
        return class_colors.get(class_name.lower(), Colors.GRAY)
    
    def draw_camera_feed(
        self,
        surface: pygame.Surface,
        camera_id: str,
        image: np.ndarray,
        detections: List[DetectedObject]
    ) -> None:
        """
        Draw camera feed with detection overlays.
        
        Args:
            surface: Surface to draw on
            camera_id: Camera identifier
            image: Camera image (numpy array)
            detections: List of detected objects
        """
        if camera_id not in self.camera_rects:
            return
        
        rect = self.camera_rects[camera_id]
        
        # Convert image to pygame surface
        if image is not None:
            if len(image.shape) == 2:
                # Grayscale
                image = np.stack([image] * 3, axis=-1)
            
            # Resize image to fit rect
            image_surface = pygame.surfarray.make_surface(
                np.transpose(image, (1, 0, 2))
            )
            image_surface = pygame.transform.scale(image_surface, (rect.width, rect.height))
            surface.blit(image_surface, rect)
        else:
            # Draw placeholder
            pygame.draw.rect(surface, Colors.BG_PANEL, rect)
            placeholder = self.font_small.render(f"{camera_id}", True, Colors.GRAY)
            text_rect = placeholder.get_rect(center=rect.center)
            surface.blit(placeholder, text_rect)
        
        # Draw detection overlays
        for det in detections:
            self._draw_detection_overlay(surface, rect, det)
        
        # Draw camera label
        label = self.font_tiny.render(camera_id.replace("_", " ").title(), True, Colors.WHITE)
        surface.blit(label, (rect.x + 5, rect.y + 5))
        
        # Draw border if selected
        if self.selected_camera == camera_id:
            pygame.draw.rect(surface, Colors.CYAN, rect, 3)
    
    def _draw_detection_overlay(
        self,
        surface: pygame.Surface,
        camera_rect: pygame.Rect,
        detection: DetectedObject
    ) -> None:
        """Draw detection bounding box overlay."""
        x1, y1, x2, y2 = detection.bbox_2d
        
        # Scale to camera rect
        scale_x = camera_rect.width / 1920  # Assuming 1920x1080 camera
        scale_y = camera_rect.height / 1080
        
        bbox_rect = pygame.Rect(
            camera_rect.x + int(x1 * scale_x),
            camera_rect.y + int(y1 * scale_y),
            int((x2 - x1) * scale_x),
            int((y2 - y1) * scale_y)
        )
        
        color = self._get_object_color(detection.class_name)
        
        # Draw bounding box
        pygame.draw.rect(surface, color, bbox_rect, 2)
        
        # Draw label
        label_text = f"{detection.class_name} {detection.confidence:.2f}"
        label = self.font_tiny.render(label_text, True, color)
        surface.blit(label, (bbox_rect.x, bbox_rect.y - 15))
    
    def draw_glass_panel(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        alpha: int = 180,
        border_radius: int = 10
    ) -> None:
        """
        Draw glass morphism panel with blur effect.
        
        Args:
            surface: Surface to draw on
            rect: Panel rectangle
            alpha: Transparency level (0-255)
            border_radius: Corner radius
        """
        # Create or reuse glass surface
        key = (rect.width, rect.height)
        if key not in self._glass_surfaces:
            self._glass_surfaces[key] = pygame.Surface(
                (rect.width, rect.height), pygame.SRCALPHA
            )
        
        glass_surf = self._glass_surfaces[key]
        glass_surf.fill((0, 0, 0, 0))  # Clear
        
        # Draw rounded rectangle
        pygame.draw.rect(
            glass_surf,
            (*Colors.BG_PANEL[:3], alpha),
            (0, 0, rect.width, rect.height),
            border_radius=border_radius
        )
        
        # Draw border
        pygame.draw.rect(
            glass_surf,
            (*Colors.GRAY_DARK[:3], alpha + 40),
            (0, 0, rect.width, rect.height),
            width=1,
            border_radius=border_radius
        )
        
        # Add subtle gradient effect
        for i in range(5):
            gradient_alpha = int(alpha * (1 - i / 5) * 0.3)
            pygame.draw.rect(
                glass_surf,
                (255, 255, 255, gradient_alpha),
                (border_radius, i, rect.width - 2 * border_radius, 1)
            )
        
        surface.blit(glass_surf, rect.topleft)
    
    def draw_gauge(
        self,
        surface: pygame.Surface,
        value: float,
        max_value: float,
        center: Tuple[int, int],
        radius: int,
        label: str,
        unit: str = "",
        color: Optional[Tuple[int, int, int]] = None
    ) -> None:
        """
        Draw circular gauge with digital readout.
        
        Args:
            surface: Surface to draw on
            value: Current value
            max_value: Maximum value
            center: Center position (x, y)
            radius: Gauge radius
            label: Gauge label
            unit: Value unit
            color: Gauge color (default: cyan)
        """
        if color is None:
            color = Colors.CYAN
        
        cx, cy = center
        
        # Draw background arc
        pygame.draw.circle(surface, Colors.GRAY_DARK, center, radius, 8)
        
        # Calculate angle for value
        ratio = min(value / max_value, 1.0) if max_value > 0 else 0
        start_angle = math.radians(135)
        end_angle = math.radians(135 + 270 * ratio)
        
        # Draw value arc
        self._draw_arc(surface, center, radius, start_angle, end_angle, color, 8)
        
        # Draw digital value
        value_text = f"{value:.1f}"
        value_surf = self.font_medium.render(value_text, True, Colors.WHITE)
        value_rect = value_surf.get_rect(center=(cx, cy - 10))
        surface.blit(value_surf, value_rect)
        
        # Draw unit
        if unit:
            unit_surf = self.font_tiny.render(unit, True, Colors.GRAY)
            unit_rect = unit_surf.get_rect(center=(cx, cy + 15))
            surface.blit(unit_surf, unit_rect)
        
        # Draw label
        label_surf = self.font_small.render(label, True, Colors.GRAY_LIGHT)
        label_rect = label_surf.get_rect(center=(cx, cy + radius + 15))
        surface.blit(label_surf, label_rect)
    
    def _draw_arc(
        self,
        surface: pygame.Surface,
        center: Tuple[int, int],
        radius: int,
        start_angle: float,
        end_angle: float,
        color: Tuple[int, int, int],
        width: int
    ) -> None:
        """Draw arc segment."""
        cx, cy = center
        points = []
        num_segments = 60
        
        for i in range(num_segments + 1):
            t = i / num_segments
            angle = start_angle + (end_angle - start_angle) * t
            x = cx + int(radius * math.cos(angle))
            y = cy + int(radius * math.sin(angle))
            points.append((x, y))
        
        for i in range(len(points) - 1):
            pygame.draw.line(surface, color, points[i], points[i + 1], width)
    
    def _draw_vehicle_status(
        self,
        surface: pygame.Surface,
        vehicle_state: VehicleState
    ) -> None:
        """Draw vehicle status panel."""
        panel_x = self.right_panel_rect.x + 20
        panel_y = self.right_panel_rect.y + 20
        
        # Speedometer
        speed_kmh = vehicle_state.speed * 3.6  # Convert m/s to km/h
        self.draw_gauge(
            surface, speed_kmh, 200,
            (panel_x + 100, panel_y + 100), 80,
            "SPEED", "km/h", Colors.CYAN
        )
        
        # Steering indicator
        panel_y += 200
        self._draw_steering_indicator(
            surface, (panel_x + 100, panel_y + 60),
            vehicle_state.steering_angle
        )
        
        # Pedal indicators
        panel_y += 140
        self._draw_pedal_indicators(
            surface, panel_x, panel_y,
            vehicle_state.accelerator, vehicle_state.brake
        )
        
        # ADAS status
        panel_y += 120
        self._draw_adas_status(surface, panel_x, panel_y, vehicle_state)
        
        # Gear indicator
        panel_y += 100
        self._draw_gear_indicator(surface, panel_x + 100, panel_y + 30, vehicle_state.gear)
    
    def _draw_steering_indicator(
        self,
        surface: pygame.Surface,
        center: Tuple[int, int],
        angle: float
    ) -> None:
        """Draw steering wheel position indicator."""
        cx, cy = center
        radius = 50
        
        # Draw wheel circle
        pygame.draw.circle(surface, Colors.GRAY_DARK, center, radius, 4)
        
        # Draw steering indicator line
        rad = math.radians(-angle)
        end_x = cx + int(radius * math.sin(rad))
        end_y = cy - int(radius * math.cos(rad))
        
        pygame.draw.line(surface, Colors.CYAN, center, (end_x, end_y), 4)
        
        # Draw center dot
        pygame.draw.circle(surface, Colors.WHITE, center, 6)
        
        # Draw angle text
        angle_text = self.font_small.render(f"{angle:.1f}°", True, Colors.WHITE)
        angle_rect = angle_text.get_rect(center=(cx, cy + radius + 20))
        surface.blit(angle_text, angle_rect)
        
        # Label
        label = self.font_tiny.render("STEERING", True, Colors.GRAY)
        label_rect = label.get_rect(center=(cx, cy - radius - 15))
        surface.blit(label, label_rect)
    
    def _draw_pedal_indicators(
        self,
        surface: pygame.Surface,
        x: int,
        y: int,
        accelerator: float,
        brake: float
    ) -> None:
        """Draw accelerator and brake pedal indicators."""
        bar_width = 60
        bar_height = 100
        
        # Accelerator
        ax = x + 20
        pygame.draw.rect(surface, Colors.GRAY_DARK, (ax, y, bar_width, bar_height))
        accel_height = int(bar_height * accelerator)
        if accel_height > 0:
            accel_rect = pygame.Rect(
                ax, y + bar_height - accel_height,
                bar_width, accel_height
            )
            pygame.draw.rect(surface, Colors.GREEN, accel_rect)
        pygame.draw.rect(surface, Colors.GRAY, (ax, y, bar_width, bar_height), 2)
        
        accel_label = self.font_tiny.render("ACC", True, Colors.GRAY)
        surface.blit(accel_label, (ax + 15, y + bar_height + 5))
        
        # Brake
        bx = x + 100
        pygame.draw.rect(surface, Colors.GRAY_DARK, (bx, y, bar_width, bar_height))
        brake_height = int(bar_height * brake)
        if brake_height > 0:
            brake_rect = pygame.Rect(
                bx, y + bar_height - brake_height,
                bar_width, brake_height
            )
            pygame.draw.rect(surface, Colors.RED, brake_rect)
        pygame.draw.rect(surface, Colors.GRAY, (bx, y, bar_width, bar_height), 2)
        
        brake_label = self.font_tiny.render("BRK", True, Colors.GRAY)
        surface.blit(brake_label, (bx + 18, y + bar_height + 5))
    
    def _draw_adas_status(
        self,
        surface: pygame.Surface,
        x: int,
        y: int,
        vehicle_state: VehicleState
    ) -> None:
        """Draw ADAS feature status indicators."""
        features = [
            (ADASFeature.TACC, "TACC"),
            (ADASFeature.LKA, "LKA"),
            (ADASFeature.AEB, "AEB"),
            (ADASFeature.BSD, "BSD"),
        ]
        
        box_size = 50
        spacing = 60
        
        for i, (feature, label) in enumerate(features):
            active = vehicle_state.adas_active.get(feature, False)
            bx = x + i * spacing
            
            # Draw status box
            color = Colors.GREEN if active else Colors.GRAY_DARK
            pygame.draw.rect(surface, color, (bx, y, box_size, box_size), border_radius=5)
            pygame.draw.rect(surface, Colors.GRAY, (bx, y, box_size, box_size), 2, border_radius=5)
            
            # Draw label
            label_surf = self.font_tiny.render(label, True, Colors.WHITE)
            label_rect = label_surf.get_rect(center=(bx + box_size // 2, y + box_size // 2))
            surface.blit(label_surf, label_rect)
        
        # ADAS title
        title = self.font_small.render("ADAS STATUS", True, Colors.GRAY)
        surface.blit(title, (x, y - 25))
    
    def _draw_gear_indicator(
        self,
        surface: pygame.Surface,
        cx: int,
        cy: int,
        gear: str
    ) -> None:
        """Draw gear indicator."""
        gears = ["P", "R", "N", "D"]
        box_width = 35
        box_height = 40
        spacing = 40
        
        start_x = cx - (len(gears) * spacing) // 2 + box_width // 2
        
        for i, g in enumerate(gears):
            gx = start_x + i * spacing
            is_active = (g == gear.upper())
            
            color = Colors.CYAN if is_active else Colors.GRAY_DARK
            text_color = Colors.BG_DARK if is_active else Colors.GRAY
            
            rect = pygame.Rect(gx - box_width // 2, cy - box_height // 2, box_width, box_height)
            pygame.draw.rect(surface, color, rect, border_radius=5)
            
            if not is_active:
                pygame.draw.rect(surface, Colors.GRAY, rect, 1, border_radius=5)
            
            gear_surf = self.font_medium.render(g, True, text_color)
            gear_rect = gear_surf.get_rect(center=(gx, cy))
            surface.blit(gear_surf, gear_rect)
    
    def _draw_performance_metrics(
        self,
        surface: pygame.Surface,
        metrics: PerformanceMetrics
    ) -> None:
        """Draw performance metrics."""
        x = self.right_panel_rect.x + 20
        y = self.right_panel_rect.bottom - 150
        
        # Title
        title = self.font_small.render("PERFORMANCE", True, Colors.GRAY)
        surface.blit(title, (x, y))
        y += 30
        
        # FPS
        avg_fps = sum(self.fps_history) / len(self.fps_history) if self.fps_history else metrics.fps
        fps_text = f"FPS: {avg_fps:.1f}"
        fps_surf = self.font_tiny.render(fps_text, True, Colors.GREEN if avg_fps > 55 else Colors.YELLOW)
        surface.blit(fps_surf, (x, y))
        y += 20
        
        # Inference time
        inf_text = f"Inference: {metrics.inference_time_ms:.1f}ms"
        inf_color = Colors.GREEN if metrics.inference_time_ms < 20 else Colors.YELLOW if metrics.inference_time_ms < 50 else Colors.RED
        inf_surf = self.font_tiny.render(inf_text, True, inf_color)
        surface.blit(inf_surf, (x, y))
        y += 20
        
        # Episode reward
        reward_text = f"Reward: {metrics.episode_reward:.2f}"
        reward_color = Colors.GREEN if metrics.episode_reward > 0 else Colors.RED
        reward_surf = self.font_tiny.render(reward_text, True, reward_color)
        surface.blit(reward_surf, (x, y))
        y += 20
        
        # Safety score
        safety_text = f"Safety: {metrics.safety_score:.0f}%"
        safety_color = Colors.GREEN if metrics.safety_score > 90 else Colors.YELLOW if metrics.safety_score > 70 else Colors.RED
        safety_surf = self.font_tiny.render(safety_text, True, safety_color)
        surface.blit(safety_surf, (x, y))
    
    def _draw_control_bar(
        self,
        surface: pygame.Surface,
        vehicle_state: Optional[VehicleState]
    ) -> None:
        """Draw bottom control bar."""
        bar_y = self.control_bar_rect.y + 15
        
        # Mode indicator
        if vehicle_state:
            mode = vehicle_state.drive_mode
            mode_colors = {
                DriveMode.MANUAL: Colors.GRAY,
                DriveMode.AUTO: Colors.CYAN,
                DriveMode.TRAINING: Colors.MAGENTA,
                DriveMode.EMERGENCY: Colors.RED,
            }
            mode_color = mode_colors.get(mode, Colors.GRAY)
            
            # Draw mode pill
            mode_text = mode.name.upper()
            mode_surf = self.font_medium.render(mode_text, True, Colors.WHITE)
            mode_rect = mode_surf.get_rect()
            pill_rect = pygame.Rect(
                self.control_bar_rect.x + 20,
                bar_y - 5,
                mode_rect.width + 30,
                mode_rect.height + 10
            )
            pygame.draw.rect(surface, mode_color, pill_rect, border_radius=15)
            surface.blit(mode_surf, (pill_rect.x + 15, pill_rect.y + 5))
        
        # Turn signals
        signal_x = self.control_bar_rect.centerx - 50
        left_color = Colors.GREEN if vehicle_state and vehicle_state.turn_signal == "left" else Colors.GRAY_DARK
        right_color = Colors.GREEN if vehicle_state and vehicle_state.turn_signal == "right" else Colors.GRAY_DARK
        
        # Left arrow
        left_arrow = [(signal_x, bar_y + 10), (signal_x + 20, bar_y), (signal_x + 20, bar_y + 20)]
        pygame.draw.polygon(surface, left_color, left_arrow)
        
        # Right arrow
        signal_x += 80
        right_arrow = [(signal_x + 20, bar_y + 10), (signal_x, bar_y), (signal_x, bar_y + 20)]
        pygame.draw.polygon(surface, right_color, right_arrow)
        
        # Headlights indicator
        light_x = self.control_bar_rect.right - 150
        light_color = Colors.CYAN if vehicle_state and vehicle_state.headlights else Colors.GRAY_DARK
        pygame.draw.circle(surface, light_color, (light_x, bar_y + 10), 10)
        light_label = self.font_tiny.render("LIGHTS", True, light_color)
        surface.blit(light_label, (light_x - 15, bar_y + 25))
        
        # Wipers indicator
        wiper_x = self.control_bar_rect.right - 80
        wiper_color = Colors.CYAN if vehicle_state and vehicle_state.wipers else Colors.GRAY_DARK
        pygame.draw.circle(surface, wiper_color, (wiper_x, bar_y + 10), 10)
        wiper_label = self.font_tiny.render("WIPER", True, wiper_color)
        surface.blit(wiper_label, (wiper_x - 12, bar_y + 25))
    
    def _draw_branding(self, surface: pygame.Surface) -> None:
        """Draw SYNAPSCAPE branding."""
        # Title in top center
        title = self.font_large.render("SYNAPSCAPE", True, Colors.CYAN)
        subtitle = self.font_small.render("Mapping the Neural Road", True, Colors.MAGENTA)
        
        title_x = self.screen_width // 2 - title.get_width() // 2
        title_y = 20
        
        surface.blit(title, (title_x, title_y))
        surface.blit(subtitle, (title_x + 20, title_y + 45))
        
        # Decorative line
        line_y = title_y + 75
        pygame.draw.line(
            surface, Colors.CYAN,
            (self.bev_rect.left, line_y),
            (self.bev_rect.right, line_y), 2
        )
    
    def handle_click(self, pos: Tuple[int, int]) -> Optional[str]:
        """
        Handle mouse click for camera selection.
        
        Args:
            pos: Mouse position (x, y)
            
        Returns:
            Selected camera ID or None
        """
        for cam_id, rect in self.camera_rects.items():
            if rect.collidepoint(pos):
                self.selected_camera = cam_id
                return cam_id
        return None
    
    def toggle_fullscreen(self) -> None:
        """Toggle fullscreen mode."""
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.screen = pygame.display.set_mode(
                (self.screen_width, self.screen_height),
                pygame.FULLSCREEN | pygame.DOUBLEBUF
            )
        else:
            self.screen = pygame.display.set_mode(
                (self.screen_width, self.screen_height),
                pygame.RESIZABLE | pygame.DOUBLEBUF
            )
    
    def get_fps(self) -> float:
        """Get current FPS."""
        return self.clock.get_fps()
    
    def tick(self, fps: Optional[int] = None) -> float:
        """
        Update clock and return delta time.
        
        Args:
            fps: Target FPS (uses self.target_fps if None)
            
        Returns:
            Delta time in seconds
        """
        target = fps or self.target_fps
        dt = self.clock.tick(target) / 1000.0
        self.update(dt)
        return dt
    
    def quit(self) -> None:
        """Clean up and quit pygame."""
        pygame.quit()


# =============================================================================
# Demo / Test Code
# =============================================================================

def create_demo_bev_data() -> BEVData:
    """Create demo BEV data for testing."""
    bev = BEVData()
    
    # Add some detected objects
    bev.objects = [
        DetectedObject(
            id=1,
            class_name="vehicle",
            confidence=0.95,
            bbox_2d=(100, 200, 300, 400),
            bbox_3d=np.array([
                [15, -2, 0], [19, -2, 0], [19, 2, 0], [15, 2, 0],
                [15, -2, 1.5], [19, -2, 1.5], [19, 2, 1.5], [15, 2, 1.5]
            ]),
            position=np.array([17, 0, 0]),
            velocity=np.array([10, 0, 0]),
            trajectory=[np.array([17 + i * 2, i * 0.5, 0]) for i in range(10)]
        ),
        DetectedObject(
            id=2,
            class_name="pedestrian",
            confidence=0.87,
            bbox_2d=(500, 300, 550, 450),
            bbox_3d=np.array([
                [8, 3, 0], [9, 3, 0], [9, 4, 0], [8, 4, 0],
                [8, 3, 1.7], [9, 3, 1.7], [9, 4, 1.7], [8, 4, 1.7]
            ]),
            position=np.array([8.5, 3.5, 0]),
            velocity=np.array([1, 0.5, 0]),
        ),
    ]
    
    # Add lane markings
    bev.lane_markings = [
        np.array([[-5, 0, 0], [-5, 20, 0], [-5, 40, 0], [-5, 60, 0]]),
        np.array([[5, 0, 0], [5, 20, 0], [5, 40, 0], [5, 60, 0]]),
    ]
    
    # Add road boundaries
    bev.road_boundaries = [
        np.array([[-10, -20, 0], [-10, 80, 0]]),
        np.array([[10, -20, 0], [10, 80, 0]]),
    ]
    
    # Add traffic lights
    bev.traffic_lights = [
        {"position": np.array([0, 50, 3]), "state": "green"},
        {"position": np.array([5, 50, 3]), "state": "red"},
    ]
    
    # Add predicted trajectory
    t = np.linspace(0, 5, 50)
    bev.predicted_trajectory = np.array([
        [i * 3, 0.1 * i * i, 0] for i in range(30)
    ])
    
    return bev


def create_demo_vehicle_state() -> VehicleState:
    """Create demo vehicle state for testing."""
    return VehicleState(
        speed=15.5,  # m/s (~55 km/h)
        steering_angle=5.2,
        accelerator=0.3,
        brake=0.0,
        gear="D",
        turn_signal="off",
        headlights=True,
        wipers=False,
        drive_mode=DriveMode.AUTO,
        adas_active={
            ADASFeature.TACC: True,
            ADASFeature.LKA: True,
            ADASFeature.AEB: True,
            ADASFeature.BSD: False,
        }
    )


def create_demo_metrics() -> PerformanceMetrics:
    """Create demo performance metrics for testing."""
    return PerformanceMetrics(
        fps=58.5,
        inference_time_ms=12.3,
        episode_reward=145.7,
        safety_score=98.5,
        cpu_usage=45.2,
        memory_usage=2.1,
    )


def main():
    """Main demo function."""
    # Create visualizer
    visualizer = Visualizer(screen_width=1920, screen_height=1080, fullscreen=False)
    
    # Create demo data
    vehicle_state = create_demo_vehicle_state()
    bev_data = create_demo_bev_data()
    metrics = create_demo_metrics()
    
    # Create dummy camera images
    camera_images = {}
    for cam_id in visualizer.camera_rects.keys():
        # Create gradient image
        img = np.zeros((270, 480, 3), dtype=np.uint8)
        for i in range(480):
            img[:, i, 0] = int(255 * i / 480)
            img[:, i, 1] = int(128)
            img[:, i, 2] = int(255 * (1 - i / 480))
        camera_images[cam_id] = img
    
    # Main loop
    running = True
    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_f:
                    visualizer.toggle_fullscreen()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                visualizer.handle_click(event.pos)
        
        # Update demo data
        vehicle_state.speed = 15.5 + 2 * math.sin(visualizer.animation_time)
        vehicle_state.steering_angle = 5.2 * math.sin(visualizer.animation_time * 0.5)
        
        # Render dashboard
        visualizer.render_dashboard(
            vehicle_state=vehicle_state,
            bev=bev_data,
            metrics=metrics,
            camera_images=camera_images
        )
        
        # Update display
        pygame.display.flip()
        
        # Cap FPS
        visualizer.tick(60)
    
    visualizer.quit()


if __name__ == "__main__":
    main()
