"""
SYNAPSCAPE InspectorConsole Agent
Tagline: "Mapping the Neural Road"

A comprehensive developer debugging and neural network visualization console
for real-time monitoring of AI training and inference.

Author: SYNAPSCAPE Team
"""

import pygame
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import math
import time
from datetime import datetime

# Initialize PyGame font module
pygame.font.init()


class LogLevel(Enum):
    """Log message severity levels."""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class LogEntry:
    """Single log entry with timestamp and level."""
    message: str
    level: LogLevel
    timestamp: float = field(default_factory=time.time)
    
    def formatted(self) -> str:
        """Get formatted log string."""
        time_str = datetime.fromtimestamp(self.timestamp).strftime("%H:%M:%S.%f")[:-3]
        return f"[{time_str}] [{self.level.value.upper()}] {self.message}"


@dataclass
class LayerInfo:
    """Information about a neural network layer."""
    name: str
    layer_type: str
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    parameters: int
    activation: Optional[np.ndarray] = None
    gradients: Optional[np.ndarray] = None
    inference_time_ms: float = 0.0


@dataclass
class TrainingStats:
    """Training statistics container."""
    # Loss values
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy_loss: float = 0.0
    total_loss: float = 0.0
    
    # Rewards and performance
    episode_reward: float = 0.0
    avg_reward: float = 0.0
    episode_length: int = 0
    
    # Training parameters
    learning_rate: float = 0.001
    kl_divergence: float = 0.0
    
    # System metrics
    memory_usage_mb: float = 0.0
    gpu_utilization: float = 0.0
    batch_processing_rate: float = 0.0
    
    # History for graphs
    loss_history: deque = field(default_factory=lambda: deque(maxlen=1000))
    reward_history: deque = field(default_factory=lambda: deque(maxlen=1000))
    lr_history: deque = field(default_factory=lambda: deque(maxlen=1000))
    kl_history: deque = field(default_factory=lambda: deque(maxlen=1000))


class InspectorConsole:
    """
    Developer debugging console for neural network visualization and training monitoring.
    
    Provides real-time visualization of:
    - Neural network architecture and forward pass
    - Weight/activation heatmaps
    - Training metrics graphs
    - System performance statistics
    - Debug logging
    
    Attributes:
        width: Console width in pixels
        height: Console height in pixels
        visible: Whether console is currently visible
        font_small: Small font for labels
        font_medium: Medium font for headers
        font_large: Large font for titles
    """
    
    # Color scheme - Dark Tesla-style theme
    COLORS = {
        'background': (15, 15, 25),
        'panel_bg': (25, 25, 40),
        'border': (60, 60, 80),
        'text_primary': (220, 220, 230),
        'text_secondary': (150, 150, 170),
        'accent': (0, 200, 255),
        'accent_secondary': (255, 100, 150),
        'accent_tertiary': (100, 255, 150),
        'success': (50, 200, 100),
        'warning': (255, 180, 50),
        'error': (255, 80, 80),
        'heatmap_low': (20, 20, 60),
        'heatmap_high': (255, 100, 50),
        'neuron_active': (0, 200, 255),
        'neuron_inactive': (60, 60, 80),
        'gradient_positive': (0, 200, 100),
        'gradient_negative': (255, 80, 80),
    }
    
    # Log level colors
    LOG_COLORS = {
        LogLevel.DEBUG: (150, 150, 170),
        LogLevel.INFO: (220, 220, 230),
        LogLevel.WARNING: (255, 180, 50),
        LogLevel.ERROR: (255, 80, 80),
        LogLevel.CRITICAL: (255, 50, 50),
    }
    
    def __init__(self, width: int = 800, height: int = 600):
        """
        Initialize the InspectorConsole.
        
        Args:
            width: Console width in pixels
            height: Console height in pixels
        """
        self.width = width
        self.height = height
        self.visible = False
        self.opacity = 230  # Background opacity (0-255)
        
        # Fonts
        self.font_small = pygame.font.SysFont('consolas', 10)
        self.font_medium = pygame.font.SysFont('consolas', 12)
        self.font_large = pygame.font.SysFont('consolas', 16)
        self.font_title = pygame.font.SysFont('consolas', 20, bold=True)
        
        # Layout sections
        self.margin = 10
        self.panel_padding = 8
        self.border_width = 1
        
        # Calculate section rectangles
        self._calculate_layout()
        
        # Log storage
        self.log_entries: deque = deque(maxlen=100)
        self.log_scroll_offset = 0
        
        # Training state
        self.training_stats = TrainingStats()
        self.is_training_paused = False
        self.step_mode = False
        self.step_requested = False
        
        # Network visualization state
        self.network_layers: List[LayerInfo] = []
        self.forward_pass_progress = 0.0
        self.selected_layer_index = -1
        self.animation_time = 0.0
        
        # Performance tracking
        self.frame_times: deque = deque(maxlen=60)
        self.last_frame_time = time.time()
        
        # UI controls
        self.buttons: List[Dict[str, Any]] = []
        self._create_buttons()
        
        # Heatmap cache
        self.heatmap_surface_cache: Dict[str, pygame.Surface] = {}
        
        # Graph data
        self.graph_colors = {
            'policy_loss': (255, 100, 150),
            'value_loss': (100, 150, 255),
            'entropy': (100, 255, 150),
            'reward': (255, 200, 50),
            'learning_rate': (200, 100, 255),
            'kl_divergence': (255, 150, 100),
        }
        
    def _calculate_layout(self) -> None:
        """Calculate the layout rectangles for all console sections."""
        m = self.margin
        p = self.panel_padding
        
        # Main console rect
        self.console_rect = pygame.Rect(0, 0, self.width, self.height)
        
        # Top: Neural network architecture (35% height)
        nn_height = int(self.height * 0.35)
        self.nn_rect = pygame.Rect(m, m, self.width - 2*m, nn_height - m)
        
        # Middle: Heatmaps (25% height)
        heatmap_y = nn_height + m
        heatmap_height = int(self.height * 0.25)
        self.heatmap_rect = pygame.Rect(m, heatmap_y, 
                                        int(self.width * 0.6) - m, 
                                        heatmap_height - m)
        
        # Middle-right: Statistics (same height as heatmap)
        stats_x = int(self.width * 0.6) + m
        self.stats_rect = pygame.Rect(stats_x, heatmap_y,
                                      self.width - stats_x - m,
                                      heatmap_height - m)
        
        # Bottom: Training metrics graphs (25% height)
        graphs_y = heatmap_y + heatmap_height
        graphs_height = int(self.height * 0.25)
        self.graphs_rect = pygame.Rect(m, graphs_y,
                                       int(self.width * 0.7) - m,
                                       graphs_height - m)
        
        # Bottom-right: Debug controls
        controls_x = int(self.width * 0.7) + m
        self.controls_rect = pygame.Rect(controls_x, graphs_y,
                                         self.width - controls_x - m,
                                         graphs_height - m)
        
        # Right side: Log panel (full height, 25% width)
        log_width = int(self.width * 0.25)
        log_x = self.width - log_width - m
        self.log_rect = pygame.Rect(log_x, m, log_width, self.height - 2*m)
        
        # Adjust main sections to leave room for log panel
        log_left = log_x - m
        self.nn_rect.width = log_left - 2*m
        self.heatmap_rect.width = int(log_left * 0.6) - m
        self.stats_rect = pygame.Rect(
            int(log_left * 0.6) + 2*m, heatmap_y,
            int(log_left * 0.4) - 3*m, heatmap_height - m
        )
        self.graphs_rect.width = int(log_left * 0.7) - m
        self.controls_rect = pygame.Rect(
            int(log_left * 0.7) + 2*m, graphs_y,
            int(log_left * 0.3) - 3*m, graphs_height - m
        )
        
    def _create_buttons(self) -> None:
        """Create UI control buttons."""
        btn_width = self.controls_rect.width - 2 * self.panel_padding
        btn_height = 24
        btn_x = self.controls_rect.x + self.panel_padding
        btn_y_start = self.controls_rect.y + 35
        
        self.buttons = [
            {
                'id': 'pause_resume',
                'rect': pygame.Rect(btn_x, btn_y_start, btn_width, btn_height),
                'label': '⏸ Pause',
                'action': self._toggle_pause,
                'color': self.COLORS['warning'],
            },
            {
                'id': 'step',
                'rect': pygame.Rect(btn_x, btn_y_start + 30, btn_width, btn_height),
                'label': '⏭ Step',
                'action': self._request_step,
                'color': self.COLORS['accent'],
            },
            {
                'id': 'lr_up',
                'rect': pygame.Rect(btn_x, btn_y_start + 60, btn_width // 2 - 2, btn_height),
                'label': 'LR +',
                'action': lambda: self._adjust_lr(1.1),
                'color': self.COLORS['success'],
            },
            {
                'id': 'lr_down',
                'rect': pygame.Rect(btn_x + btn_width // 2 + 2, btn_y_start + 60, 
                                   btn_width // 2 - 2, btn_height),
                'label': 'LR -',
                'action': lambda: self._adjust_lr(0.9),
                'color': self.COLORS['error'],
            },
            {
                'id': 'clear_logs',
                'rect': pygame.Rect(btn_x, btn_y_start + 90, btn_width, btn_height),
                'label': '🗑 Clear Logs',
                'action': self._clear_logs,
                'color': self.COLORS['text_secondary'],
            },
        ]
        
    def toggle_visibility(self) -> bool:
        """
        Toggle console visibility.
        
        Returns:
            New visibility state
        """
        self.visible = not self.visible
        self.log_message(f"Console {'shown' if self.visible else 'hidden'}", 
                        LogLevel.DEBUG)
        return self.visible
    
    def show(self) -> None:
        """Show the console."""
        self.visible = True
        
    def hide(self) -> None:
        """Hide the console."""
        self.visible = False
        
    def log_message(self, message: str, level: LogLevel = LogLevel.INFO) -> None:
        """
        Add a log entry to the console.
        
        Args:
            message: Log message text
            level: Severity level of the message
        """
        entry = LogEntry(message=message, level=level)
        self.log_entries.append(entry)
        
    def update_training_stats(self, stats: TrainingStats) -> None:
        """
        Update training statistics.
        
        Args:
            stats: New training statistics
        """
        self.training_stats = stats
        
    def update_network_layers(self, layers: List[LayerInfo]) -> None:
        """
        Update neural network layer information.
        
        Args:
            layers: List of layer information objects
        """
        self.network_layers = layers
        
    def set_forward_pass_progress(self, progress: float) -> None:
        """
        Set the forward pass animation progress.
        
        Args:
            progress: Progress value from 0.0 to 1.0
        """
        self.forward_pass_progress = max(0.0, min(1.0, progress))
        
    def render(self, surface: pygame.Surface, 
               decision_agent: Optional[Any] = None,
               training_stats: Optional[TrainingStats] = None) -> None:
        """
        Render the console to the given surface.
        
        Args:
            surface: PyGame surface to render to
            decision_agent: Optional decision agent for network visualization
            training_stats: Optional training statistics to display
        """
        if not self.visible:
            return
            
        # Update animation time
        current_time = time.time()
        dt = current_time - self.last_frame_time
        self.last_frame_time = current_time
        self.animation_time += dt
        
        # Track frame time
        self.frame_times.append(dt)
        
        # Update stats if provided
        if training_stats:
            self.training_stats = training_stats
            
        # Create console surface with alpha
        console_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        console_surface.fill((*self.COLORS['background'], self.opacity))
        
        # Draw all sections
        self._draw_background(console_surface)
        self._draw_network_architecture(console_surface, self.nn_rect)
        self._draw_heatmaps(console_surface, self.heatmap_rect)
        self._draw_statistics(console_surface, self.stats_rect)
        self._draw_graphs(console_surface, self.graphs_rect)
        self._draw_controls(console_surface, self.controls_rect)
        self._draw_log_panel(console_surface, self.log_rect)
        self._draw_header(console_surface)
        
        # Blit to main surface
        surface.blit(console_surface, (0, 0))
        
    def _draw_background(self, surface: pygame.Surface) -> None:
        """Draw console background with grid pattern."""
        # Main background
        pygame.draw.rect(surface, (*self.COLORS['background'], self.opacity), 
                        self.console_rect)
        
        # Grid pattern
        grid_color = (*self.COLORS['border'], 30)
        grid_spacing = 40
        
        for x in range(0, self.width, grid_spacing):
            pygame.draw.line(surface, grid_color, (x, 0), (x, self.height))
        for y in range(0, self.height, grid_spacing):
            pygame.draw.line(surface, grid_color, (0, y), (self.width, y))
            
    def _draw_header(self, surface: pygame.Surface) -> None:
        """Draw console header with title and FPS."""
        # Title
        title = self.font_title.render(
            "◈ SYNAPSCAPE InspectorConsole ◈", 
            True, self.COLORS['accent']
        )
        surface.blit(title, (self.margin + 5, self.margin - 2))
        
        # FPS counter
        if len(self.frame_times) > 0:
            avg_frame_time = sum(self.frame_times) / len(self.frame_times)
            fps = int(1.0 / avg_frame_time) if avg_frame_time > 0 else 0
            fps_text = self.font_medium.render(f"FPS: {fps}", True, 
                                              self.COLORS['text_secondary'])
            surface.blit(fps_text, (self.width - 100, self.margin + 5))
            
    def draw_network_architecture(self, surface: pygame.Surface, 
                                  rect: pygame.Rect) -> None:
        """
        Draw neural network architecture diagram.
        
        Args:
            surface: Surface to draw on
            rect: Bounding rectangle for the diagram
        """
        self._draw_network_architecture(surface, rect)
        
    def _draw_network_architecture(self, surface: pygame.Surface,
                                   rect: pygame.Rect) -> None:
        """Internal method to draw network architecture."""
        # Panel background
        pygame.draw.rect(surface, (*self.COLORS['panel_bg'], 200), rect, 
                        border_radius=4)
        pygame.draw.rect(surface, self.COLORS['border'], rect, 1, border_radius=4)
        
        # Title
        title = self.font_large.render("Neural Architecture", True, 
                                      self.COLORS['text_primary'])
        surface.blit(title, (rect.x + 8, rect.y + 5))
        
        if not self.network_layers:
            # Draw placeholder
            placeholder = self.font_medium.render("No network data available", 
                                                 True, self.COLORS['text_secondary'])
            surface.blit(placeholder, (rect.centerx - 60, rect.centery))
            return
            
        # Calculate layer positions
        layer_spacing = rect.width / (len(self.network_layers) + 1)
        layer_x_start = rect.x + layer_spacing
        layer_y = rect.centery
        
        # Draw connections first (behind layers)
        for i in range(len(self.network_layers) - 1):
            x1 = layer_x_start + i * layer_spacing
            x2 = layer_x_start + (i + 1) * layer_spacing
            
            # Animate forward pass
            if self.forward_pass_progress > 0:
                progress_x = x1 + (x2 - x1) * self.forward_pass_progress
                pygame.draw.line(surface, self.COLORS['accent'],
                               (x1, layer_y), (progress_x, layer_y), 3)
            
            # Base connection
            pygame.draw.line(surface, self.COLORS['border'],
                           (x1, layer_y), (x2, layer_y), 1)
            
        # Draw layers
        for i, layer in enumerate(self.network_layers):
            x = layer_x_start + i * layer_spacing
            
            # Layer size based on output dimensions
            size = min(50, max(20, int(layer.output_shape[-1] ** 0.5 * 3)))
            
            # Layer color based on activation
            if layer.activation is not None:
                activation_mean = np.mean(np.abs(layer.activation))
                intensity = min(255, int(activation_mean * 255))
                color = (intensity, 200, 255)
            else:
                color = self.COLORS['neuron_inactive']
                
            # Draw layer node
            rect_layer = pygame.Rect(x - size//2, layer_y - size//2, size, size)
            pygame.draw.rect(surface, color, rect_layer, border_radius=3)
            pygame.draw.rect(surface, self.COLORS['border'], rect_layer, 1, 
                           border_radius=3)
            
            # Layer name
            name_text = self.font_small.render(layer.name[:8], True, 
                                              self.COLORS['text_secondary'])
            surface.blit(name_text, (x - name_text.get_width()//2, 
                                    layer_y + size//2 + 3))
            
            # Layer type
            type_text = self.font_small.render(layer.layer_type[:6], True,
                                              self.COLORS['text_secondary'])
            surface.blit(type_text, (x - type_text.get_width()//2,
                                    layer_y - size//2 - 12))
            
            # Inference time
            if layer.inference_time_ms > 0:
                time_text = self.font_small.render(
                    f"{layer.inference_time_ms:.1f}ms", True,
                    self.COLORS['text_secondary'])
                surface.blit(time_text, (x - time_text.get_width()//2,
                                        layer_y + size//2 + 15))
                                        
    def draw_heatmap(self, surface: pygame.Surface, data: np.ndarray,
                     rect: pygame.Rect, title: str = "") -> None:
        """
        Draw a data heatmap.
        
        Args:
            surface: Surface to draw on
            data: 2D numpy array to visualize
            rect: Bounding rectangle
            title: Optional title for the heatmap
        """
        self._draw_heatmaps(surface, rect, data, title)
        
    def _draw_heatmaps(self, surface: pygame.Surface, rect: pygame.Rect,
                       data: Optional[np.ndarray] = None,
                       title: str = "") -> None:
        """Draw activation/weight heatmaps."""
        # Panel background
        pygame.draw.rect(surface, (*self.COLORS['panel_bg'], 200), rect,
                        border_radius=4)
        pygame.draw.rect(surface, self.COLORS['border'], rect, 1, border_radius=4)
        
        # Title
        panel_title = self.font_large.render("Activations & Weights", True,
                                            self.COLORS['text_primary'])
        surface.blit(panel_title, (rect.x + 8, rect.y + 5))
        
        if data is not None:
            # Draw provided data
            self._draw_single_heatmap(surface, data, 
                                     pygame.Rect(rect.x + 5, rect.y + 30,
                                                rect.width - 10, rect.height - 35),
                                     title)
            return
            
        # Default: show sample heatmaps
        heatmap_size = min((rect.width - 20) // 2, rect.height - 40)
        
        # Sample activation heatmap
        sample_activation = np.random.randn(16, 16) * 0.5
        if self.network_layers and self.network_layers[0].activation is not None:
            act = self.network_layers[0].activation.flatten()
            size = int(np.sqrt(len(act))) if len(act) > 0 else 16
            if size * size <= len(act):
                sample_activation = act[:size*size].reshape(size, size)
                
        self._draw_single_heatmap(
            surface, sample_activation,
            pygame.Rect(rect.x + 5, rect.y + 30, heatmap_size, heatmap_size),
            "Layer 1 Activations"
        )
        
        # Sample weight heatmap
        sample_weights = np.random.randn(16, 16) * 0.3
        self._draw_single_heatmap(
            surface, sample_weights,
            pygame.Rect(rect.x + 10 + heatmap_size, rect.y + 30,
                       heatmap_size, heatmap_size),
            "Weight Distribution"
        )
        
    def _draw_single_heatmap(self, surface: pygame.Surface, data: np.ndarray,
                            rect: pygame.Rect, title: str = "") -> None:
        """Draw a single heatmap with color scale."""
        if data.size == 0:
            return
            
        # Normalize data to 0-1 range
        data_min, data_max = np.min(data), np.max(data)
        if data_max > data_min:
            normalized = (data - data_min) / (data_max - data_min)
        else:
            normalized = np.zeros_like(data)
            
        # Create heatmap surface
        heatmap_w, heatmap_h = rect.width - 10, rect.height - 25
        cell_w = max(1, heatmap_w // data.shape[1])
        cell_h = max(1, heatmap_h // data.shape[0])
        
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = normalized[i, j]
                # Interpolate color
                color = self._interpolate_heatmap_color(value)
                cell_rect = pygame.Rect(
                    rect.x + 5 + j * cell_w,
                    rect.y + 20 + i * cell_h,
                    cell_w, cell_h
                )
                pygame.draw.rect(surface, color, cell_rect)
                
        # Border
        pygame.draw.rect(surface, self.COLORS['border'],
                        pygame.Rect(rect.x + 5, rect.y + 20, 
                                   data.shape[1] * cell_w, 
                                   data.shape[0] * cell_h), 1)
        
        # Title
        if title:
            title_surf = self.font_small.render(title, True, 
                                               self.COLORS['text_secondary'])
            surface.blit(title_surf, (rect.x + 5, rect.y + 5))
            
        # Min/max labels
        min_label = self.font_small.render(f"{data_min:.2f}", True,
                                          self.COLORS['text_secondary'])
        max_label = self.font_small.render(f"{data_max:.2f}", True,
                                          self.COLORS['text_secondary'])
        surface.blit(min_label, (rect.x + 5, rect.y + rect.height - 15))
        surface.blit(max_label, (rect.x + rect.width - max_label.get_width() - 5,
                                rect.y + rect.height - 15))
                                
    def _interpolate_heatmap_color(self, value: float) -> Tuple[int, int, int]:
        """Interpolate between low and high heatmap colors."""
        low = self.COLORS['heatmap_low']
        high = self.COLORS['heatmap_high']
        return tuple(int(low[i] + (high[i] - low[i]) * value) for i in range(3))
        
    def _draw_statistics(self, surface: pygame.Surface, rect: pygame.Rect) -> None:
        """Draw real-time statistics panel."""
        # Panel background
        pygame.draw.rect(surface, (*self.COLORS['panel_bg'], 200), rect,
                        border_radius=4)
        pygame.draw.rect(surface, self.COLORS['border'], rect, 1, border_radius=4)
        
        # Title
        title = self.font_large.render("Statistics", True, 
                                      self.COLORS['text_primary'])
        surface.blit(title, (rect.x + 8, rect.y + 5))
        
        # Stats to display
        stats = self.training_stats
        lines = [
            ("Memory", f"{stats.memory_usage_mb:.1f} MB", self.COLORS['accent']),
            ("GPU Util", f"{stats.gpu_utilization:.1f}%", self.COLORS['accent_secondary']),
            ("Batch Rate", f"{stats.batch_processing_rate:.1f}/s", self.COLORS['accent_tertiary']),
            ("LR", f"{stats.learning_rate:.6f}", self.COLORS['text_primary']),
            ("KL Div", f"{stats.kl_divergence:.4f}", self.COLORS['warning']),
            ("Episode Len", f"{stats.episode_length}", self.COLORS['text_secondary']),
        ]
        
        y_offset = rect.y + 30
        for label, value, color in lines:
            # Label
            label_surf = self.font_small.render(label + ":", True,
                                               self.COLORS['text_secondary'])
            surface.blit(label_surf, (rect.x + 8, y_offset))
            
            # Value
            value_surf = self.font_medium.render(value, True, color)
            surface.blit(value_surf, (rect.x + rect.width - value_surf.get_width() - 8,
                                     y_offset))
            
            y_offset += 22
            
        # Training status
        status_color = (self.COLORS['success'] if not self.is_training_paused 
                       else self.COLORS['warning'])
        status_text = "RUNNING" if not self.is_training_paused else "PAUSED"
        status_surf = self.font_medium.render(status_text, True, status_color)
        surface.blit(status_surf, (rect.centerx - status_surf.get_width()//2,
                                  rect.bottom - 25))
                                  
    def draw_graph(self, surface: pygame.Surface, data_points: List[float],
                   rect: pygame.Rect, title: str = "",
                   color: Tuple[int, int, int] = (0, 200, 255)) -> None:
        """
        Draw a line graph.
        
        Args:
            surface: Surface to draw on
            data_points: List of y-values to plot
            rect: Bounding rectangle
            title: Graph title
            color: Line color
        """
        self._draw_single_graph(surface, data_points, rect, title, color)
        
    def _draw_graphs(self, surface: pygame.Surface, rect: pygame.Rect) -> None:
        """Draw training metrics graphs."""
        # Panel background
        pygame.draw.rect(surface, (*self.COLORS['panel_bg'], 200), rect,
                        border_radius=4)
        pygame.draw.rect(surface, self.COLORS['border'], rect, 1, border_radius=4)
        
        # Title
        title = self.font_large.render("Training Metrics", True,
                                      self.COLORS['text_primary'])
        surface.blit(title, (rect.x + 8, rect.y + 5))
        
        # Sub-rectangles for different graphs
        graph_w = (rect.width - 20) // 2
        graph_h = (rect.height - 40) // 2
        
        graphs = [
            (pygame.Rect(rect.x + 5, rect.y + 30, graph_w, graph_h),
             list(self.training_stats.loss_history)[-100:] if self.training_stats.loss_history else [],
             "Total Loss", self.graph_colors['policy_loss']),
            (pygame.Rect(rect.x + 10 + graph_w, rect.y + 30, graph_w, graph_h),
             list(self.training_stats.reward_history)[-100:] if self.training_stats.reward_history else [],
             "Reward", self.graph_colors['reward']),
            (pygame.Rect(rect.x + 5, rect.y + 35 + graph_h, graph_w, graph_h),
             list(self.training_stats.lr_history)[-100:] if self.training_stats.lr_history else [],
             "Learning Rate", self.graph_colors['learning_rate']),
            (pygame.Rect(rect.x + 10 + graph_w, rect.y + 35 + graph_h, graph_w, graph_h),
             list(self.training_stats.kl_history)[-100:] if self.training_stats.kl_history else [],
             "KL Divergence", self.graph_colors['kl_divergence']),
        ]
        
        for graph_rect, data, graph_title, graph_color in graphs:
            self._draw_single_graph(surface, data, graph_rect, graph_title, graph_color)
            
    def _draw_single_graph(self, surface: pygame.Surface, data: List[float],
                          rect: pygame.Rect, title: str,
                          color: Tuple[int, int, int]) -> None:
        """Draw a single line graph."""
        if not data or len(data) < 2:
            # Empty graph placeholder
            pygame.draw.rect(surface, (*self.COLORS['background'], 150), rect)
            pygame.draw.rect(surface, self.COLORS['border'], rect, 1)
            empty_text = self.font_small.render("No data", True,
                                               self.COLORS['text_secondary'])
            surface.blit(empty_text, (rect.centerx - 20, rect.centery - 5))
            return
            
        # Graph background
        pygame.draw.rect(surface, (*self.COLORS['background'], 150), rect)
        pygame.draw.rect(surface, self.COLORS['border'], rect, 1)
        
        # Calculate scale
        data_min, data_max = min(data), max(data)
        data_range = data_max - data_min if data_max != data_min else 1
        
        padding = 5
        graph_w = rect.width - 2 * padding
        graph_h = rect.height - 20  # Leave room for title
        
        # Draw grid lines
        for i in range(5):
            y = rect.y + 15 + (graph_h - 5) * i // 4
            pygame.draw.line(surface, (*self.COLORS['border'], 100),
                           (rect.x + padding, y),
                           (rect.x + rect.width - padding, y))
                           
        # Draw line
        points = []
        for i, value in enumerate(data):
            x = rect.x + padding + (graph_w * i // (len(data) - 1))
            normalized_y = (value - data_min) / data_range
            y = rect.y + 15 + graph_h - 5 - (graph_h - 10) * normalized_y
            points.append((x, int(y)))
            
        if len(points) > 1:
            pygame.draw.lines(surface, color, False, points, 2)
            
        # Draw current value dot
        if points:
            pygame.draw.circle(surface, color, points[-1], 3)
            
        # Title with current value
        current_val = data[-1] if data else 0
        title_text = f"{title}: {current_val:.4f}"
        title_surf = self.font_small.render(title_text, True, color)
        surface.blit(title_surf, (rect.x + padding, rect.y + 2))
        
    def _draw_controls(self, surface: pygame.Surface, rect: pygame.Rect) -> None:
        """Draw debug control buttons."""
        # Panel background
        pygame.draw.rect(surface, (*self.COLORS['panel_bg'], 200), rect,
                        border_radius=4)
        pygame.draw.rect(surface, self.COLORS['border'], rect, 1, border_radius=4)
        
        # Title
        title = self.font_large.render("Debug Controls", True,
                                      self.COLORS['text_primary'])
        surface.blit(title, (rect.x + 8, rect.y + 5))
        
        # Update button positions
        self._update_button_positions(rect)
        
        # Draw buttons
        for btn in self.buttons:
            btn_rect = btn['rect']
            
            # Button background
            color = btn['color']
            if btn['id'] == 'pause_resume':
                color = self.COLORS['success'] if self.is_training_paused else self.COLORS['warning']
                btn['label'] = '▶ Resume' if self.is_training_paused else '⏸ Pause'
                
            pygame.draw.rect(surface, (*color, 200), btn_rect, border_radius=3)
            pygame.draw.rect(surface, self.COLORS['border'], btn_rect, 1, border_radius=3)
            
            # Button text
            text = self.font_medium.render(btn['label'], True,
                                          self.COLORS['text_primary'])
            text_x = btn_rect.centerx - text.get_width() // 2
            text_y = btn_rect.centery - text.get_height() // 2
            surface.blit(text, (text_x, text_y))
            
    def _update_button_positions(self, rect: pygame.Rect) -> None:
        """Update button positions based on current rect."""
        btn_width = rect.width - 2 * self.panel_padding
        btn_height = 24
        btn_x = rect.x + self.panel_padding
        btn_y_start = rect.y + 35
        
        for i, btn in enumerate(self.buttons):
            if btn['id'] in ['lr_up', 'lr_down']:
                # These are side by side
                continue
            btn['rect'] = pygame.Rect(btn_x, btn_y_start + i * 30, 
                                     btn_width, btn_height)
                                     
        # Update LR buttons
        lr_idx = 2
        self.buttons[lr_idx]['rect'] = pygame.Rect(
            btn_x, btn_y_start + lr_idx * 30, btn_width // 2 - 2, btn_height
        )
        self.buttons[lr_idx + 1]['rect'] = pygame.Rect(
            btn_x + btn_width // 2 + 2, btn_y_start + lr_idx * 30,
            btn_width // 2 - 2, btn_height
        )
        
    def _draw_log_panel(self, surface: pygame.Surface, rect: pygame.Rect) -> None:
        """Draw log output panel."""
        # Panel background
        pygame.draw.rect(surface, (*self.COLORS['panel_bg'], 200), rect,
                        border_radius=4)
        pygame.draw.rect(surface, self.COLORS['border'], rect, 1, border_radius=4)
        
        # Title
        title = self.font_large.render("System Logs", True,
                                      self.COLORS['text_primary'])
        surface.blit(title, (rect.x + 8, rect.y + 5))
        
        # Log content area
        log_area = pygame.Rect(rect.x + 5, rect.y + 30, 
                              rect.width - 10, rect.height - 35)
        pygame.draw.rect(surface, (*self.COLORS['background'], 150), log_area)
        
        # Draw log entries
        line_height = 14
        max_lines = log_area.height // line_height
        
        entries_to_show = list(self.log_entries)[-max_lines:]
        
        y = log_area.bottom - line_height
        for entry in reversed(entries_to_show):
            color = self.LOG_COLORS.get(entry.level, self.COLORS['text_primary'])
            text = self.font_small.render(entry.formatted()[:70], True, color)
            surface.blit(text, (log_area.x + 3, y))
            y -= line_height
            
    def handle_click(self, pos: Tuple[int, int]) -> bool:
        """
        Process UI click at the given position.
        
        Args:
            pos: (x, y) click position
            
        Returns:
            True if click was handled, False otherwise
        """
        if not self.visible:
            return False
            
        for btn in self.buttons:
            if btn['rect'].collidepoint(pos):
                btn['action']()
                self.log_message(f"Clicked: {btn['label']}", LogLevel.DEBUG)
                return True
                
        return False
        
    def _toggle_pause(self) -> None:
        """Toggle training pause state."""
        self.is_training_paused = not self.is_training_paused
        status = "paused" if self.is_training_paused else "resumed"
        self.log_message(f"Training {status}", LogLevel.INFO)
        
    def _request_step(self) -> None:
        """Request a single training step."""
        self.step_requested = True
        self.step_mode = True
        self.log_message("Step requested", LogLevel.DEBUG)
        
    def _adjust_lr(self, factor: float) -> None:
        """Adjust learning rate by the given factor."""
        old_lr = self.training_stats.learning_rate
        self.training_stats.learning_rate *= factor
        self.log_message(
            f"Learning rate: {old_lr:.6f} -> {self.training_stats.learning_rate:.6f}",
            LogLevel.INFO
        )
        
    def _clear_logs(self) -> None:
        """Clear all log entries."""
        self.log_entries.clear()
        self.log_message("Logs cleared", LogLevel.DEBUG)
        
    def should_step(self) -> bool:
        """
        Check if a training step should be executed.
        
        Returns:
            True if step should execute, False otherwise
        """
        if self.step_requested:
            self.step_requested = False
            return True
        return not self.is_training_paused
        
    def get_learning_rate(self) -> float:
        """Get current learning rate."""
        return self.training_stats.learning_rate
        
    def set_learning_rate(self, lr: float) -> None:
        """Set learning rate directly."""
        self.training_stats.learning_rate = max(1e-7, lr)
        
    def add_loss_point(self, loss: float) -> None:
        """Add a loss data point."""
        self.training_stats.loss_history.append(loss)
        
    def add_reward_point(self, reward: float) -> None:
        """Add a reward data point."""
        self.training_stats.reward_history.append(reward)
        
    def add_lr_point(self, lr: float) -> None:
        """Add a learning rate data point."""
        self.training_stats.lr_history.append(lr)
        
    def add_kl_point(self, kl: float) -> None:
        """Add a KL divergence data point."""
        self.training_stats.kl_history.append(kl)


# ============================================================================
# Demo / Test Code
# ============================================================================

def demo():
    """Run a demo of the InspectorConsole."""
    pygame.init()
    
    # Create main window
    screen_width, screen_height = 1200, 800
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("SYNAPSCAPE InspectorConsole Demo - 'Mapping the Neural Road'")
    
    # Create console
    console = InspectorConsole(width=900, height=650)
    console.show()
    
    # Create sample network layers
    layers = [
        LayerInfo("Input", "Conv2d", (1, 84, 84), (32, 20, 20), 800),
        LayerInfo("Conv1", "Conv2d", (32, 20, 20), (64, 9, 9), 18496),
        LayerInfo("Conv2", "Conv2d", (64, 9, 9), (64, 7, 7), 36928),
        LayerInfo("FC1", "Linear", (3136,), (512,), 1606144),
        LayerInfo("Policy", "Linear", (512,), (9,), 4617),
        LayerInfo("Value", "Linear", (512,), (1,), 513),
    ]
    
    # Add random activations
    for layer in layers:
        layer.activation = np.random.randn(*layer.output_shape) * 0.5
        layer.inference_time_ms = np.random.uniform(0.5, 3.0)
        
    console.update_network_layers(layers)
    
    # Add some log messages
    console.log_message("SYNAPSCAPE InspectorConsole initialized", LogLevel.INFO)
    console.log_message("Neural network loaded: 6 layers, 1.6M parameters", LogLevel.INFO)
    console.log_message("Training session started", LogLevel.INFO)
    
    # Clock for frame rate control
    clock = pygame.time.Clock()
    running = True
    frame_count = 0
    
    while running:
        dt = clock.tick(60) / 1000.0  # Delta time in seconds
        frame_count += 1
        
        # Event handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_TAB:
                    console.toggle_visibility()
                elif event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    console._toggle_pause()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Left click
                    console.handle_click(event.pos)
                    
        # Update demo data
        if frame_count % 10 == 0:
            # Simulate training data
            loss = 2.0 * np.exp(-frame_count / 500) + np.random.randn() * 0.1
            reward = frame_count * 0.1 + np.random.randn() * 5
            lr = 0.001 * (0.99 ** (frame_count // 100))
            kl = 0.01 + np.random.randn() * 0.005
            
            console.add_loss_point(loss)
            console.add_reward_point(reward)
            console.add_lr_point(lr)
            console.add_kl_point(abs(kl))
            
            # Update stats
            console.training_stats.memory_usage_mb = 512 + np.random.randn() * 50
            console.training_stats.gpu_utilization = 75 + np.random.randn() * 10
            console.training_stats.batch_processing_rate = 120 + np.random.randn() * 20
            console.training_stats.episode_length = frame_count // 10
            
        # Animate forward pass
        progress = (frame_count % 60) / 60.0
        console.set_forward_pass_progress(progress)
        
        # Update layer activations
        for layer in layers:
            layer.activation = np.random.randn(*layer.output_shape) * 0.5
            
        # Render
        screen.fill((10, 10, 15))  # Dark background
        
        # Draw some "game" content behind console
        pygame.draw.rect(screen, (30, 30, 40), (50, 50, 200, 150))
        game_text = console.font_large.render("Game View (Press TAB to toggle console)", 
                                             True, (150, 150, 170))
        screen.blit(game_text, (50, 30))
        
        # Render console
        console.render(screen)
        
        # Draw instructions
        instructions = [
            "Controls:",
            "  TAB - Toggle console",
            "  SPACE - Pause/Resume training",
            "  ESC - Exit",
            "  Click buttons for debug controls"
        ]
        y = screen_height - 100
        for line in instructions:
            text = console.font_medium.render(line, True, (150, 150, 170))
            screen.blit(text, (10, y))
            y += 18
            
        pygame.display.flip()
        
    pygame.quit()


if __name__ == "__main__":
    demo()
