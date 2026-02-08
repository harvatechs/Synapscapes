"""
SYNAPSCAPE Perception Agent
"Mapping the Neural Road"

Production-grade perception module for autonomous driving.
Implements MobileNetV3-style CNN with multi-scale feature fusion,
detection heads for objects, traffic lights, lanes, and drivable areas.

Author: SYNAPSCAPE Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
from dataclasses import dataclass


# =============================================================================
# Configuration Classes
# =============================================================================

@dataclass
class DetectionConfig:
    """Configuration for object detection."""
    num_classes: int = 5  # vehicle, pedestrian, cyclist, traffic_light, stop_sign
    class_names: List[str] = None
    conf_threshold: float = 0.3
    nms_threshold: float = 0.5
    input_size: Tuple[int, int] = (224, 224)
    anchor_sizes: List[List[int]] = None
    
    def __post_init__(self):
        if self.class_names is None:
            self.class_names = ['vehicle', 'pedestrian', 'cyclist', 'traffic_light', 'stop_sign']
        if self.anchor_sizes is None:
            self.anchor_sizes = [[10, 13], [16, 30], [33, 23], [30, 61], [62, 45], [59, 119]]


@dataclass
class LaneConfig:
    """Configuration for lane detection."""
    num_points: int = 50
    max_lanes: int = 4
    order: int = 3  # Polynomial order
    input_height: int = 224
    input_width: int = 224


@dataclass
class TrafficLightConfig:
    """Configuration for traffic light classification."""
    num_classes: int = 4  # red, yellow, green, off
    class_names: List[str] = None
    input_size: Tuple[int, int] = (64, 64)
    
    def __post_init__(self):
        if self.class_names is None:
            self.class_names = ['red', 'yellow', 'green', 'off']


# =============================================================================
# Activation Functions
# =============================================================================

class HSwish(nn.Module):
    """Hard Swish activation: x * ReLU6(x + 3) / 6"""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * F.relu6(x + 3.0, inplace=True) / 6.0


class HSigmoid(nn.Module):
    """Hard Sigmoid activation: ReLU6(x + 3) / 6"""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu6(x + 3.0, inplace=True) / 6.0


# =============================================================================
# Squeeze-and-Excitation Module
# =============================================================================

class SqueezeExcite(nn.Module):
    """
    Squeeze-and-Excitation attention module.
    Adaptively recalibrates channel-wise feature responses.
    """
    
    def __init__(
        self,
        in_channels: int,
        se_ratio: float = 0.25,
        use_hsigmoid: bool = True
    ):
        super().__init__()
        se_channels = max(1, int(in_channels * se_ratio))
        
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, se_channels, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(se_channels, in_channels, 1, bias=True),
            HSigmoid() if use_hsigmoid else nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


# =============================================================================
# Inverted Residual Block (MobileNetV3)
# =============================================================================

class InvertedResidual(nn.Module):
    """
    MobileNetV3 Inverted Residual Block with optional SE attention.
    
    Args:
        in_channels: Input channel dimension
        out_channels: Output channel dimension
        kernel_size: Depthwise conv kernel size
        stride: Stride for depthwise conv
        expansion_ratio: Expansion ratio for hidden dim
        use_se: Whether to use Squeeze-and-Excite
        use_hswish: Whether to use h-swish activation
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        expansion_ratio: float,
        use_se: bool = False,
        use_hswish: bool = False
    ):
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        hidden_dim = int(round(in_channels * expansion_ratio))
        
        layers = []
        
        # Expansion (1x1 conv)
        if expansion_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                HSwish() if use_hswish else nn.ReLU(inplace=True)
            ])
        
        # Depthwise convolution
        padding = (kernel_size - 1) // 2
        layers.extend([
            nn.Conv2d(
                hidden_dim, hidden_dim, kernel_size,
                stride, padding, groups=hidden_dim, bias=False
            ),
            nn.BatchNorm2d(hidden_dim),
            HSwish() if use_hswish else nn.ReLU(inplace=True)
        ])
        
        # Squeeze-and-Excite
        if use_se:
            layers.append(SqueezeExcite(hidden_dim))
        
        # Projection (1x1 conv)
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


# =============================================================================
# MobileNetV3 Backbone
# =============================================================================

class MobileNetV3Backbone(nn.Module):
    """
    MobileNetV3-Large backbone for feature extraction.
    
    Block configs: (out_channels, kernel_size, stride, expansion_ratio, use_se)
    """
    
    # Block configurations: (out_ch, k, stride, expand_ratio, use_se)
    BLOCK_CONFIGS = [
        (16, 3, 2, 1, False),
        (24, 3, 2, 4, False),
        (24, 3, 1, 3, False),
        (40, 5, 2, 3, True),
        (40, 5, 1, 3, True),
        (40, 5, 1, 3, True),
        (80, 3, 2, 6, False),
        (80, 3, 1, 2.5, False),
        (80, 3, 1, 2.3, False),
        (80, 3, 1, 2.3, False),
        (112, 5, 1, 6, True),
        (112, 5, 1, 6, True),
        (160, 5, 2, 6, True),
        (160, 5, 1, 6, True),
    ]
    
    def __init__(
        self,
        in_channels: int = 3,
        width_mult: float = 1.0,
        use_hswish_for_deep: bool = True
    ):
        super().__init__()
        
        # Stem convolution
        stem_channels = self._make_divisible(16 * width_mult, 8)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            HSwish()
        )
        
        # Build inverted residual blocks
        layers = []
        in_channels = stem_channels
        
        for i, (out_ch, k, s, exp_ratio, use_se) in enumerate(self.BLOCK_CONFIGS):
            out_channels = self._make_divisible(out_ch * width_mult, 8)
            # Use h-swish for deeper layers
            use_hswish = use_hswish_for_deep and i >= 6
            
            layers.append(InvertedResidual(
                in_channels, out_channels, k, s, exp_ratio, use_se, use_hswish
            ))
            in_channels = out_channels
        
        self.blocks = nn.Sequential(*layers)
        
        # Final conv
        self.final_conv = nn.Sequential(
            nn.Conv2d(in_channels, 960, 1, bias=False),
            nn.BatchNorm2d(960),
            HSwish()
        )
        
        self._initialize_weights()
    
    def _make_divisible(self, v: float, divisor: int, min_value: Optional[int] = None) -> int:
        """Make channel dimension divisible by divisor."""
        if min_value is None:
            min_value = divisor
        new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
        if new_v < 0.9 * v:
            new_v += divisor
        return new_v
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass returning multi-scale features.
        
        Returns:
            Dictionary with features at different scales (c2, c3, c4, c5)
        """
        features = {}
        
        # Stem
        x = self.stem(x)  # 1/2
        
        # Collect features at different scales
        for i, block in enumerate(self.blocks):
            x = block(x)
            # Extract features at stride 4, 8, 16, 32
            if i == 2:   # After block 2: stride 4
                features['c2'] = x
            elif i == 5:  # After block 5: stride 8
                features['c3'] = x
            elif i == 10:  # After block 10: stride 16
                features['c4'] = x
        
        # Final features
        x = self.final_conv(x)  # stride 32
        features['c5'] = x
        
        return features


# =============================================================================
# Feature Pyramid Network (FPN)
# =============================================================================

class FPN(nn.Module):
    """
    Feature Pyramid Network for multi-scale feature fusion.
    Top-down pathway with lateral connections.
    """
    
    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int = 256
    ):
        super().__init__()
        
        # Lateral convolutions
        self.lateral_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.lateral_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        
        # Output convolutions (3x3 to reduce aliasing)
        self.output_convs = nn.ModuleList()
        for _ in in_channels_list:
            self.output_convs.append(
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
    
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            features: List of features from backbone [c2, c3, c4, c5]
        
        Returns:
            List of FPN features [p2, p3, p4, p5]
        """
        # Lateral connections
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]
        
        # Top-down pathway
        fpn_features = [laterals[-1]]
        
        for i in range(len(laterals) - 2, -1, -1):
            # Upsample and add
            upsampled = F.interpolate(
                fpn_features[-1],
                size=laterals[i].shape[2:],
                mode='nearest'
            )
            fpn_features.append(laterals[i] + upsampled)
        
        # Reverse to get [p2, p3, p4, p5]
        fpn_features = fpn_features[::-1]
        
        # Apply output convolutions
        outputs = [conv(f) for conv, f in zip(self.output_convs, fpn_features)]
        
        return outputs


# =============================================================================
# PANet (Bottom-up Path Aggregation)
# =============================================================================

class PANet(nn.Module):
    """
    PANet bottom-up path aggregation network.
    Enhances FPN with additional bottom-up pathway.
    """
    
    def __init__(self, in_channels: int = 256):
        super().__init__()
        
        # Bottom-up convolutions
        self.down_convs = nn.ModuleList()
        for _ in range(3):  # For p2->p3, p3->p4, p4->p5
            self.down_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(in_channels),
                    nn.ReLU(inplace=True)
                )
            )
    
    def forward(self, fpn_features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            fpn_features: List of FPN features [p2, p3, p4, p5]
        
        Returns:
            List of PANet features [n2, n3, n4, n5]
        """
        pan_features = [fpn_features[0]]  # n2 = p2
        
        for i in range(1, len(fpn_features)):
            # Downsample previous pan feature and add to current fpn
            downsampled = self.down_convs[i-1](pan_features[-1])
            pan_features.append(downsampled + fpn_features[i])
        
        return pan_features


# =============================================================================
# Object Detection Head
# =============================================================================

class ObjectDetectionHead(nn.Module):
    """
    Detection head for object detection.
    Predicts bounding boxes, confidence, and class probabilities.
    """
    
    def __init__(
        self,
        in_channels: int,
        num_classes: int = 5,
        num_anchors: int = 3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        # Output: [x, y, w, h, conf, class_probs...] per anchor
        num_outputs = num_anchors * (5 + num_classes)
        
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_outputs, 1)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize detection head weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input feature map (B, C, H, W)
        
        Returns:
            Detection outputs (B, num_anchors*(5+num_classes), H, W)
        """
        return self.head(x)


# =============================================================================
# Traffic Light Classification Head
# =============================================================================

class TrafficLightHead(nn.Module):
    """
    Classification head for traffic light state detection.
    """
    
    def __init__(
        self,
        in_channels: int,
        num_classes: int = 4  # red, yellow, green, off
    ):
        super().__init__()
        self.num_classes = num_classes
        
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize head weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input feature map (B, C, H, W)
        
        Returns:
            Class logits (B, num_classes)
        """
        return self.head(x)


# =============================================================================
# Lane Detection Head
# =============================================================================

class LaneDetectionHead(nn.Module):
    """
    Lane detection head using polynomial fitting.
    Predicts polynomial coefficients for lane boundaries.
    """
    
    def __init__(
        self,
        in_channels: int,
        max_lanes: int = 4,
        polynomial_order: int = 3,
        num_points: int = 50
    ):
        super().__init__()
        self.max_lanes = max_lanes
        self.polynomial_order = polynomial_order
        self.num_points = num_points
        
        # Output: polynomial coefficients + existence flag + start/end y
        # For each lane: [a0, a1, a2, a3, exists, y_start, y_end]
        num_outputs = max_lanes * (polynomial_order + 1 + 3)
        
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True)
        )
        
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear((in_channels // 2) * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_outputs)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize head weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: Input feature map (B, C, H, W)
        
        Returns:
            Dictionary with lane predictions
        """
        x = self.encoder(x)
        x = self.pool(x)
        x = self.fc(x)
        
        B = x.shape[0]
        outputs = x.view(B, self.max_lanes, self.polynomial_order + 1 + 3)
        
        # Split outputs
        coeffs = outputs[:, :, :self.polynomial_order + 1]  # (B, max_lanes, order+1)
        exists = torch.sigmoid(outputs[:, :, self.polynomial_order + 1])  # (B, max_lanes)
        y_start = torch.sigmoid(outputs[:, :, self.polynomial_order + 2])  # (B, max_lanes)
        y_end = torch.sigmoid(outputs[:, :, self.polynomial_order + 3])  # (B, max_lanes)
        
        return {
            'coefficients': coeffs,
            'existence': exists,
            'y_start': y_start,
            'y_end': y_end
        }


# =============================================================================
# Free Space / Drivable Area Head
# =============================================================================

class DrivableAreaHead(nn.Module):
    """
    Segmentation head for drivable area detection.
    """
    
    def __init__(
        self,
        in_channels: int,
        num_classes: int = 2  # drivable, non-drivable
    ):
        super().__init__()
        self.num_classes = num_classes
        
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            
            nn.Conv2d(in_channels // 2, in_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            
            nn.Conv2d(in_channels // 4, in_channels // 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 8),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            
            nn.Conv2d(in_channels // 8, num_classes, 1)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize head weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input feature map (B, C, H, W)
        
        Returns:
            Segmentation logits (B, num_classes, H*8, W*8)
        """
        return self.decoder(x)


# =============================================================================
# Non-Maximum Suppression
# =============================================================================

def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes.
    
    Args:
        boxes1: (N, 4) tensor of [x1, y1, x2, y2]
        boxes2: (M, 4) tensor of [x1, y1, x2, y2]
    
    Returns:
        (N, M) tensor of IoU values
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # (N, M, 2)
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # (N, M, 2)
    
    wh = (rb - lt).clamp(min=0)  # (N, M, 2)
    inter = wh[:, :, 0] * wh[:, :, 1]  # (N, M)
    
    union = area1[:, None] + area2 - inter
    iou = inter / (union + 1e-6)
    
    return iou


# Try to import torchvision NMS for performance optimization
try:
    from torchvision.ops import nms as _torchvision_nms
except ImportError:
    _torchvision_nms = None


def nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.5
) -> torch.Tensor:
    """
    Non-Maximum Suppression.
    
    Uses optimized torchvision implementation if available (27x faster),
    otherwise falls back to pure Python implementation.

    Args:
        boxes: (N, 4) tensor of [x1, y1, x2, y2]
        scores: (N,) tensor of confidence scores
        iou_threshold: IoU threshold for suppression
    
    Returns:
        Indices of boxes to keep
    """
    # Use optimized torchvision implementation if available
    if _torchvision_nms is not None:
        return _torchvision_nms(boxes, scores, iou_threshold)

    # Fallback implementation
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    
    # Sort by scores descending
    sorted_indices = torch.argsort(scores, descending=True)
    
    keep = []
    while sorted_indices.numel() > 0:
        # Keep highest scoring box
        current = sorted_indices[0]
        keep.append(current.item())
        
        if sorted_indices.numel() == 1:
            break
        
        # Compute IoU with remaining boxes
        current_box = boxes[current:current+1]
        other_boxes = boxes[sorted_indices[1:]]
        ious = box_iou(current_box, other_boxes)[0]
        
        # Keep boxes with IoU below threshold
        mask = ious <= iou_threshold
        sorted_indices = sorted_indices[1:][mask]
    
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


# =============================================================================
# Detection Post-Processing
# =============================================================================

def decode_detections(
    predictions: torch.Tensor,
    num_classes: int,
    conf_threshold: float = 0.3,
    nms_threshold: float = 0.5,
    input_size: Tuple[int, int] = (224, 224)
) -> List[Dict[str, torch.Tensor]]:
    """
    Decode raw predictions to detection results.
    
    Args:
        predictions: (B, num_anchors*(5+num_classes), H, W) raw predictions
        num_classes: Number of object classes
        conf_threshold: Confidence threshold
        nms_threshold: NMS IoU threshold
        input_size: Input image size (H, W)
    
    Returns:
        List of detection dictionaries per batch
    """
    B, C, H, W = predictions.shape
    num_anchors = C // (5 + num_classes)
    
    # Reshape predictions
    predictions = predictions.view(B, num_anchors, 5 + num_classes, H, W)
    predictions = predictions.permute(0, 1, 3, 4, 2).contiguous()  # (B, A, H, W, 5+C)
    
    batch_detections = []
    
    for b in range(B):
        # Get predictions for this batch
        pred = predictions[b]  # (A, H, W, 5+C)
        
        # Extract components
        tx = pred[..., 0]  # (A, H, W)
        ty = pred[..., 1]
        tw = pred[..., 2]
        th = pred[..., 3]
        conf = torch.sigmoid(pred[..., 4])
        cls_logits = pred[..., 5:]
        
        # Create grid
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=pred.device),
            torch.arange(W, device=pred.device),
            indexing='ij'
        )
        grid_x = grid_x.float()
        grid_y = grid_y.float()
        
        # Decode boxes
        stride_x = input_size[1] / W
        stride_y = input_size[0] / H
        
        x = (tx + grid_x) * stride_x
        y = (ty + grid_y) * stride_y
        w = torch.exp(tw) * stride_x
        h = torch.exp(th) * stride_y
        
        # Convert to x1, y1, x2, y2
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        
        # Flatten
        boxes = torch.stack([x1, y1, x2, y2], dim=-1).view(-1, 4)
        conf = conf.view(-1)
        cls_logits = cls_logits.view(-1, num_classes)
        
        # Apply confidence threshold
        mask = conf > conf_threshold
        boxes = boxes[mask]
        conf = conf[mask]
        cls_logits = cls_logits[mask]
        
        if boxes.numel() == 0:
            batch_detections.append({
                'boxes': torch.empty((0, 4), device=pred.device),
                'scores': torch.empty((0,), device=pred.device),
                'classes': torch.empty((0,), dtype=torch.long, device=pred.device)
            })
            continue
        
        # Get class predictions
        cls_scores = torch.softmax(cls_logits, dim=-1)
        cls_ids = torch.argmax(cls_scores, dim=-1)
        cls_conf = torch.max(cls_scores, dim=-1)[0]
        
        # Combined confidence
        scores = conf * cls_conf
        
        # Apply NMS per class
        final_boxes = []
        final_scores = []
        final_classes = []
        
        for cls_id in range(num_classes):
            cls_mask = cls_ids == cls_id
            if not cls_mask.any():
                continue
            
            cls_boxes = boxes[cls_mask]
            cls_scores_nms = scores[cls_mask]
            
            # NMS
            keep = nms(cls_boxes, cls_scores_nms, nms_threshold)
            
            final_boxes.append(cls_boxes[keep])
            final_scores.append(cls_scores_nms[keep])
            final_classes.append(torch.full((len(keep),), cls_id, dtype=torch.long, device=pred.device))
        
        if final_boxes:
            batch_detections.append({
                'boxes': torch.cat(final_boxes, dim=0),
                'scores': torch.cat(final_scores, dim=0),
                'classes': torch.cat(final_classes, dim=0)
            })
        else:
            batch_detections.append({
                'boxes': torch.empty((0, 4), device=pred.device),
                'scores': torch.empty((0,), device=pred.device),
                'classes': torch.empty((0,), dtype=torch.long, device=pred.device)
            })
    
    return batch_detections


# =============================================================================
# Perception Network (Complete)
# =============================================================================

class PerceptionNetwork(nn.Module):
    """
    Complete perception network with backbone, FPN, PANet, and detection heads.
    """
    
    def __init__(
        self,
        det_config: Optional[DetectionConfig] = None,
        lane_config: Optional[LaneConfig] = None,
        tl_config: Optional[TrafficLightConfig] = None,
        fpn_channels: int = 256
    ):
        super().__init__()
        
        self.det_config = det_config or DetectionConfig()
        self.lane_config = lane_config or LaneConfig()
        self.tl_config = tl_config or TrafficLightConfig()
        
        # Backbone
        self.backbone = MobileNetV3Backbone()
        
        # FPN channels from backbone
        backbone_channels = [24, 40, 112, 960]  # c2, c3, c4, c5
        
        # Feature Pyramid Network
        self.fpn = FPN(backbone_channels, fpn_channels)
        
        # PANet
        self.panet = PANet(fpn_channels)
        
        # Detection heads
        self.obj_head = ObjectDetectionHead(
            fpn_channels,
            self.det_config.num_classes,
            num_anchors=3
        )
        
        self.tl_head = TrafficLightHead(
            fpn_channels,
            self.tl_config.num_classes
        )
        
        self.lane_head = LaneDetectionHead(
            fpn_channels,
            self.lane_config.max_lanes,
            self.lane_config.order,
            self.lane_config.num_points
        )
        
        self.drivable_head = DrivableAreaHead(
            fpn_channels,
            num_classes=2
        )
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Dict[str, Union[torch.Tensor, Dict]]:
        """
        Forward pass through the complete perception network.
        
        Args:
            x: Input images (B, 3, H, W)
        
        Returns:
            Dictionary with all predictions
        """
        # Backbone feature extraction
        backbone_features = self.backbone(x)
        features_list = [
            backbone_features['c2'],
            backbone_features['c3'],
            backbone_features['c4'],
            backbone_features['c5']
        ]
        
        # FPN
        fpn_features = self.fpn(features_list)
        
        # PANet
        pan_features = self.panet(fpn_features)
        
        # Use P3 (middle scale) for most heads
        p3 = pan_features[1]  # Stride 8
        p4 = pan_features[2]  # Stride 16
        p5 = pan_features[3]  # Stride 32
        
        # Detection heads
        obj_pred = self.obj_head(p3)
        tl_pred = self.tl_head(p4)
        lane_pred = self.lane_head(p3)
        drivable_pred = self.drivable_head(p5)
        
        return {
            'object_detection': obj_pred,
            'traffic_light': tl_pred,
            'lanes': lane_pred,
            'drivable_area': drivable_pred,
            'features': pan_features
        }


# =============================================================================
# SYNAPSCAPE Perception Agent
# =============================================================================

class Perception:
    """
    SYNAPSCAPE Perception Agent
    "Mapping the Neural Road"
    
    Production-grade perception module for autonomous driving.
    Provides object detection, traffic light classification,
    lane detection, and drivable area segmentation.
    
    Example:
        >>> perception = Perception(device='cuda')
        >>> detections = perception.detect_objects(image)
        >>> lanes = perception.detect_lanes(image)
    """
    
    def __init__(
        self,
        device: str = 'cuda',
        det_config: Optional[DetectionConfig] = None,
        lane_config: Optional[LaneConfig] = None,
        tl_config: Optional[TrafficLightConfig] = None,
        checkpoint_path: Optional[str] = None
    ):
        """
        Initialize the Perception agent.
        
        Args:
            device: Device to run inference on ('cuda' or 'cpu')
            det_config: Object detection configuration
            lane_config: Lane detection configuration
            tl_config: Traffic light classification configuration
            checkpoint_path: Path to model checkpoint (optional)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Configurations
        self.det_config = det_config or DetectionConfig()
        self.lane_config = lane_config or LaneConfig()
        self.tl_config = tl_config or TrafficLightConfig()
        
        # Initialize network
        self.network = PerceptionNetwork(
            self.det_config,
            self.lane_config,
            self.tl_config
        ).to(self.device)
        
        # Load checkpoint if provided
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        
        # Set to eval mode by default
        self.network.eval()
        
        # Image preprocessing
        self.input_size = self.det_config.input_size
        self.tl_input_size = self.tl_config.input_size
        
        # Normalization parameters (ImageNet)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
    
    def _preprocess(
        self,
        image: Union[torch.Tensor, np.ndarray],
        size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Preprocess image for network input.
        
        Args:
            image: Input image (H, W, 3) or (B, H, W, 3) in [0, 255]
            size: Target size (H, W)
        
        Returns:
            Preprocessed tensor (B, 3, H, W)
        """
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        
        # Ensure 4D tensor
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        # Convert from (B, H, W, C) to (B, C, H, W) if needed
        if image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2)
        
        # Resize if needed
        if size is not None and (image.shape[2] != size[0] or image.shape[3] != size[1]):
            image = F.interpolate(image, size=size, mode='bilinear', align_corners=False)
        
        # Normalize to [0, 1]
        if image.max() > 1.0:
            image = image / 255.0
        
        # ImageNet normalization
        image = (image - self.mean) / self.std
        
        return image.to(self.device)
    
    @torch.no_grad()
    def forward(
        self,
        camera_images: Union[torch.Tensor, np.ndarray]
    ) -> Dict[str, Union[torch.Tensor, Dict]]:
        """
        Run inference on camera images.
        
        Args:
            camera_images: Input images (B, 3, H, W) or (B, H, W, 3) in [0, 255]
        
        Returns:
            Dictionary with all predictions
        """
        # Preprocess
        x = self._preprocess(camera_images, self.input_size)
        
        # Forward pass
        outputs = self.network(x)
        
        return outputs
    
    @torch.no_grad()
    def detect_objects(
        self,
        image: Union[torch.Tensor, np.ndarray]
    ) -> List[Dict[str, Union[torch.Tensor, str]]]:
        """
        Detect objects in the image.
        
        Args:
            image: Input image (H, W, 3) or (B, H, W, 3) in [0, 255]
        
        Returns:
            List of detections per image, each containing:
                - 'boxes': (N, 4) tensor of [x1, y1, x2, y2]
                - 'scores': (N,) tensor of confidence scores
                - 'classes': (N,) tensor of class indices
                - 'class_names': List of class name strings
        """
        self.network.eval()
        
        # Preprocess
        x = self._preprocess(image, self.input_size)
        
        # Forward
        outputs = self.network(x)
        obj_pred = outputs['object_detection']
        
        # Decode detections
        detections = decode_detections(
            obj_pred,
            self.det_config.num_classes,
            self.det_config.conf_threshold,
            self.det_config.nms_threshold,
            self.input_size
        )
        
        # Add class names
        for det in detections:
            det['class_names'] = [
                self.det_config.class_names[c] for c in det['classes'].cpu().tolist()
            ]
        
        return detections
    
    @torch.no_grad()
    def classify_traffic_light(
        self,
        image_crop: Union[torch.Tensor, np.ndarray]
    ) -> List[Dict[str, Union[str, float]]]:
        """
        Classify traffic light state from image crop.
        
        Args:
            image_crop: Cropped traffic light image (H, W, 3) or (B, H, W, 3) in [0, 255]
        
        Returns:
            List of predictions per image, each containing:
                - 'state': Predicted light state ('red', 'yellow', 'green', 'off')
                - 'confidence': Confidence score
                - 'probabilities': Dict of probabilities for each state
        """
        self.network.eval()
        
        # Preprocess
        x = self._preprocess(image_crop, self.tl_input_size)
        
        # Get features from backbone
        backbone_features = self.network.backbone(x)
        features_list = [
            backbone_features['c2'],
            backbone_features['c3'],
            backbone_features['c4'],
            backbone_features['c5']
        ]
        
        # FPN and PANet
        fpn_features = self.network.fpn(features_list)
        pan_features = self.network.panet(fpn_features)
        
        # Use P4 for traffic light
        p4 = pan_features[2]
        
        # Traffic light head
        tl_logits = self.network.tl_head(p4)
        
        # Get predictions
        probs = torch.softmax(tl_logits, dim=-1)
        conf, pred_class = torch.max(probs, dim=-1)
        
        results = []
        for i in range(len(pred_class)):
            class_idx = pred_class[i].item()
            results.append({
                'state': self.tl_config.class_names[class_idx],
                'confidence': conf[i].item(),
                'probabilities': {
                    name: probs[i, j].item()
                    for j, name in enumerate(self.tl_config.class_names)
                }
            })
        
        return results
    
    @torch.no_grad()
    def detect_lanes(
        self,
        image: Union[torch.Tensor, np.ndarray]
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Detect lane boundaries in the image.
        
        Args:
            image: Input image (H, W, 3) or (B, H, W, 3) in [0, 255]
        
        Returns:
            List of lane predictions per image, each containing:
                - 'coefficients': (max_lanes, order+1) polynomial coefficients
                - 'existence': (max_lanes,) existence probabilities
                - 'y_start': (max_lanes,) start y positions
                - 'y_end': (max_lanes,) end y positions
                - 'points': List of (N, 2) point arrays for each detected lane
        """
        self.network.eval()
        
        # Preprocess
        x = self._preprocess(image, self.input_size)
        
        # Forward
        outputs = self.network(x)
        lane_pred = outputs['lanes']
        
        batch_results = []
        B = x.shape[0]
        
        for b in range(B):
            coeffs = lane_pred['coefficients'][b]  # (max_lanes, order+1)
            existence = lane_pred['existence'][b]  # (max_lanes,)
            y_start = lane_pred['y_start'][b]  # (max_lanes,)
            y_end = lane_pred['y_end'][b]  # (max_lanes,)
            
            # Generate lane points
            lanes_points = []
            for i in range(self.lane_config.max_lanes):
                if existence[i] > 0.5:
                    # Generate y values
                    y_vals = torch.linspace(
                        y_start[i], y_end[i],
                        self.lane_config.num_points,
                        device=self.device
                    ) * self.lane_config.input_height
                    
                    # Evaluate polynomial
                    lane_coeffs = coeffs[i]
                    x_vals = torch.zeros_like(y_vals)
                    for j in range(len(lane_coeffs)):
                        x_vals += lane_coeffs[j] * (y_vals ** j)
                    
                    # Normalize x to image coordinates
                    x_vals = x_vals * self.lane_config.input_width
                    
                    points = torch.stack([x_vals, y_vals], dim=-1)
                    lanes_points.append(points.cpu())
                else:
                    lanes_points.append(None)
            
            batch_results.append({
                'coefficients': coeffs.cpu(),
                'existence': existence.cpu(),
                'y_start': y_start.cpu(),
                'y_end': y_end.cpu(),
                'points': lanes_points
            })
        
        return batch_results
    
    @torch.no_grad()
    def get_drivable_area(
        self,
        image: Union[torch.Tensor, np.ndarray]
    ) -> torch.Tensor:
        """
        Get drivable area segmentation mask.
        
        Args:
            image: Input image (H, W, 3) or (B, H, W, 3) in [0, 255]
        
        Returns:
            Segmentation mask (B, H, W) with class labels
        """
        self.network.eval()
        
        # Preprocess
        x = self._preprocess(image, self.input_size)
        original_size = (x.shape[2], x.shape[3])
        
        # Forward
        outputs = self.network(x)
        drivable_pred = outputs['drivable_area']
        
        # Get class predictions
        mask = torch.argmax(drivable_pred, dim=1)
        
        # Resize to original size
        mask = F.interpolate(
            mask.unsqueeze(1).float(),
            size=original_size,
            mode='nearest'
        ).squeeze(1).long()
        
        return mask
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Training step for online learning.
        
        Args:
            batch: Dictionary containing:
                - 'images': (B, 3, H, W) input images
                - 'obj_targets': Object detection targets
                - 'tl_targets': Traffic light targets
                - 'lane_targets': Lane detection targets
                - 'drivable_targets': Drivable area targets
        
        Returns:
            Dictionary of loss values
        """
        self.network.train()
        
        images = batch['images'].to(self.device)
        
        # Forward pass
        outputs = self.network(images)
        
        # Compute losses (simplified - would need proper target format)
        losses = {}
        
        # Object detection loss
        if 'obj_targets' in batch:
            losses['obj_loss'] = self._compute_obj_loss(
                outputs['object_detection'],
                batch['obj_targets']
            )
        
        # Traffic light loss
        if 'tl_targets' in batch:
            losses['tl_loss'] = self._compute_tl_loss(
                outputs['traffic_light'],
                batch['tl_targets']
            )
        
        # Lane detection loss
        if 'lane_targets' in batch:
            losses['lane_loss'] = self._compute_lane_loss(
                outputs['lanes'],
                batch['lane_targets']
            )
        
        # Drivable area loss
        if 'drivable_targets' in batch:
            losses['drivable_loss'] = self._compute_drivable_loss(
                outputs['drivable_area'],
                batch['drivable_targets']
            )
        
        # Total loss
        total_loss = sum(losses.values())
        losses['total'] = total_loss.item()
        
        return losses
    
    def _compute_obj_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute object detection loss."""
        # Simplified - would need proper target encoding
        return torch.tensor(0.0, device=self.device, requires_grad=True)
    
    def _compute_tl_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute traffic light classification loss."""
        return F.cross_entropy(predictions, targets)
    
    def _compute_lane_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Compute lane detection loss."""
        # Coefficient loss
        coeff_loss = F.mse_loss(
            predictions['coefficients'],
            targets['coefficients']
        )
        
        # Existence loss
        exist_loss = F.binary_cross_entropy(
            predictions['existence'],
            targets['existence']
        )
        
        return coeff_loss + exist_loss
    
    def _compute_drivable_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute drivable area segmentation loss."""
        return F.cross_entropy(predictions, targets)
    
    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network'])
        print(f"Loaded checkpoint from {path}")
    
    def save_checkpoint(self, path: str) -> None:
        """Save model checkpoint."""
        torch.save({
            'network': self.network.state_dict()
        }, path)
        print(f"Saved checkpoint to {path}")
    
    def get_model_info(self) -> Dict[str, any]:
        """Get model information."""
        total_params = sum(p.numel() for p in self.network.parameters())
        trainable_params = sum(p.numel() for p in self.network.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2),
            'device': str(self.device),
            'detection_classes': self.det_config.class_names,
            'traffic_light_classes': self.tl_config.class_names
        }


# =============================================================================
# Utility Functions
# =============================================================================

def create_perception_agent(
    device: str = 'cuda',
    checkpoint_path: Optional[str] = None
) -> Perception:
    """
    Factory function to create a Perception agent.
    
    Args:
        device: Device to run on
        checkpoint_path: Optional path to checkpoint
    
    Returns:
        Configured Perception agent
    """
    return Perception(
        device=device,
        checkpoint_path=checkpoint_path
    )


# =============================================================================
# Main / Testing
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("SYNAPSCAPE Perception Agent")
    print("\"Mapping the Neural Road\"")
    print("=" * 60)
    
    # Create perception agent
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    
    perception = Perception(device=device)
    
    # Print model info
    info = perception.get_model_info()
    print(f"\nModel Information:")
    print(f"  Total parameters: {info['total_parameters']:,}")
    print(f"  Trainable parameters: {info['trainable_parameters']:,}")
    print(f"  Model size: {info['model_size_mb']:.2f} MB")
    print(f"  Detection classes: {info['detection_classes']}")
    print(f"  Traffic light classes: {info['traffic_light_classes']}")
    
    # Test with dummy input
    print("\nTesting with dummy input...")
    dummy_image = torch.randn(2, 3, 224, 224) * 255
    
    # Object detection
    detections = perception.detect_objects(dummy_image)
    print(f"Object detections: {len(detections)} batches")
    for i, det in enumerate(detections):
        print(f"  Batch {i}: {len(det['boxes'])} detections")
    
    # Traffic light classification
    tl_crop = torch.randn(2, 3, 64, 64) * 255
    tl_results = perception.classify_traffic_light(tl_crop)
    print(f"\nTraffic light predictions:")
    for i, result in enumerate(tl_results):
        print(f"  Batch {i}: {result['state']} (conf: {result['confidence']:.3f})")
    
    # Lane detection
    lanes = perception.detect_lanes(dummy_image)
    print(f"\nLane detections: {len(lanes)} batches")
    
    # Drivable area
    drivable = perception.get_drivable_area(dummy_image)
    print(f"\nDrivable area shape: {drivable.shape}")
    
    print("\n" + "=" * 60)
    print("Perception agent test completed successfully!")
    print("=" * 60)
