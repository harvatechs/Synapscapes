"""
SYNAPSCAPE Prediction Agent - "Mapping the Neural Road"

Multi-modal trajectory forecasting for autonomous driving using Social LSTM
and Transformer architectures. Predicts future trajectories of surrounding
agents with uncertainty estimation and multi-modal intention prediction.

Author: SYNAPSCAPE Team
Version: 1.0.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import math


@dataclass
class PredictionConfig:
    """Configuration for prediction model."""
    # Input dimensions
    history_frames: int = 8  # T=8 history frames
    future_frames: int = 30  # T_future=30 (3 seconds at 10Hz)
    num_features: int = 8  # x, y, vx, vy, heading, bbox_w, bbox_h, class
    
    # Model architecture
    embedding_dim: int = 64
    hidden_size: int = 128
    num_layers: int = 2
    num_modes: int = 3  # K=3 modes per agent
    dropout: float = 0.1
    
    # Social pooling
    pool_size: int = 4  # Local grid size for social pooling
    pool_radius: float = 16.0  # Meters
    
    # Transformer
    num_heads: int = 8
    num_transformer_layers: int = 4
    
    # Output
    predict_yaw: bool = False  # Also predict heading


class AgentEmbedding(nn.Module):
    """
    Embedding layer for agent features.
    
    Transforms raw agent features (x, y, vx, vy, heading, bbox_w, bbox_h, class)
    into a dense representation.
    
    Args:
        input_dim: Number of input features
        embedding_dim: Output embedding dimension
    """
    
    def __init__(self, input_dim: int = 8, embedding_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        self.embed = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, F) or (B, N, F) tensor of agent features
        Returns:
            Embedded features of shape (B, T, N, embedding_dim) or (B, N, embedding_dim)
        """
        return self.embed(x)


class SocialPooling(nn.Module):
    """
    Social pooling module for aggregating neighbor hidden states.
    
    Implements local grid-based pooling where each agent aggregates
    information from neighbors within a spatial grid around them.
    
    Args:
        hidden_size: LSTM hidden dimension
        pool_size: Size of local grid (pool_size x pool_size)
        pool_radius: Spatial radius in meters
    """
    
    def __init__(self, hidden_size: int = 128, pool_size: int = 4, 
                 pool_radius: float = 16.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.pool_size = pool_size
        self.pool_radius = pool_radius
        self.cell_size = 2 * pool_radius / pool_size
        
        # MLP for processing pooled features
        self.pool_mlp = nn.Sequential(
            nn.Linear(hidden_size * pool_size * pool_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size)
        )
        
    def forward(self, hidden_states: torch.Tensor, 
                positions: torch.Tensor) -> torch.Tensor:
        """
        Perform social pooling on hidden states.
        
        Args:
            hidden_states: (B, N, H) LSTM hidden states
            positions: (B, N, 2) agent positions (x, y)
            
        Returns:
            pooled: (B, N, H) socially pooled features
        """
        B, N, H = hidden_states.shape
        device = hidden_states.device
        
        # Initialize social tensor: (B, N, pool_size, pool_size, H)
        social_tensor = torch.zeros(B, N, self.pool_size, self.pool_size, H, 
                                    device=device)
        
        # For each agent, aggregate neighbors in local grid
        for b in range(B):
            for i in range(N):
                center_pos = positions[b, i]  # (2,)
                
                for j in range(N):
                    if i == j:
                        continue
                    
                    neighbor_pos = positions[b, j]
                    rel_pos = neighbor_pos - center_pos
                    
                    # Check if within pooling radius
                    if torch.abs(rel_pos[0]) < self.pool_radius and \
                       torch.abs(rel_pos[1]) < self.pool_radius:
                        
                        # Compute grid cell
                        cell_x = int((rel_pos[0] + self.pool_radius) / self.cell_size)
                        cell_y = int((rel_pos[1] + self.pool_radius) / self.cell_size)
                        
                        # Clamp to valid range
                        cell_x = max(0, min(cell_x, self.pool_size - 1))
                        cell_y = max(0, min(cell_y, self.pool_size - 1))
                        
                        # Accumulate hidden state
                        social_tensor[b, i, cell_y, cell_x] += hidden_states[b, j]
        
        # Flatten and process through MLP
        social_flat = social_tensor.view(B, N, -1)  # (B, N, pool_size^2 * H)
        pooled = self.pool_mlp(social_flat)  # (B, N, H)
        
        return pooled


class SocialLSTMEncoder(nn.Module):
    """
    Social LSTM encoder with social pooling.
    
    Processes agent history through LSTM with periodic social pooling
    to capture interactions between agents.
    
    Args:
        embedding_dim: Input embedding dimension
        hidden_size: LSTM hidden dimension
        num_layers: Number of LSTM layers
        pool_size: Social pooling grid size
        pool_radius: Social pooling radius in meters
    """
    
    def __init__(self, embedding_dim: int = 64, hidden_size: int = 128,
                 num_layers: int = 2, pool_size: int = 4, 
                 pool_radius: float = 16.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        # Social pooling
        self.social_pool = SocialPooling(hidden_size, pool_size, pool_radius)
        
        # Fusion layer for combining LSTM output with social context
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU()
        )
        
    def forward(self, embedded: torch.Tensor, 
                positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode agent histories with social pooling.
        
        Args:
            embedded: (B, T, N, E) embedded agent features
            positions: (B, T, N, 2) agent positions over time
            
        Returns:
            hidden: (B, N, H) final hidden states
            cell: (B, N, H) final cell states
        """
        B, T, N, E = embedded.shape
        H = self.hidden_size
        
        # Reshape for LSTM: (B, T, N, E) -> (B*N, T, E)
        embedded_flat = embedded.permute(0, 2, 1, 3).reshape(B * N, T, E)
        
        # Process through LSTM
        lstm_out, (h, c) = self.lstm(embedded_flat)  # lstm_out: (B*N, T, H)
        
        # Apply social pooling at the last timestep
        # Get positions at last timestep
        last_positions = positions[:, -1, :, :2]  # (B, N, 2)
        
        # Get LSTM output at last timestep: (B*N, H) -> (B, N, H)
        last_hidden = lstm_out[:, -1, :].view(B, N, H)
        
        # Social pooling
        pooled = self.social_pool(last_hidden, last_positions)
        
        # Fuse with hidden state
        fused = self.fusion(torch.cat([last_hidden, pooled], dim=-1))
        
        # Final states
        hidden = fused  # (B, N, H)
        cell = c[-1].view(B, N, H)  # (B, N, H)
        
        return hidden, cell


class PositionalEncoding(nn.Module):
    """
    Positional encoding for temporal information in transformers.
    
    Args:
        d_model: Model dimension
        max_len: Maximum sequence length
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * 
            (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) or (B, N, T, D) tensor
        Returns:
            x with positional encoding added
        """
        if x.dim() == 3:
            return x + self.pe[:, :x.size(1)]
        else:
            return x + self.pe[:, :x.size(2)].unsqueeze(1)


class TransformerInteraction(nn.Module):
    """
    Transformer-based interaction module for agent-agent and temporal attention.
    
    Uses multi-head self-attention for capturing interactions between agents
    and cross-attention for ego-other relationships.
    
    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        dropout: Dropout rate
    """
    
    def __init__(self, d_model: int = 128, num_heads: int = 8,
                 num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Temporal self-attention (within each agent)
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.temporal_transformer = nn.TransformerEncoder(
            temporal_layer, num_layers=num_layers // 2
        )
        
        # Agent-agent self-attention (across agents at each timestep)
        agent_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.agent_transformer = nn.TransformerEncoder(
            agent_layer, num_layers=num_layers // 2
        )
        
        # Cross-attention for ego-other interaction
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU()
        )
        
    def forward(self, x: torch.Tensor, 
                ego_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Process agent features through transformer interactions.
        
        Args:
            x: (B, N, T, D) agent features
            ego_mask: (B, N) boolean mask where True indicates ego agent
            
        Returns:
            output: (B, N, D) processed features
        """
        B, N, T, D = x.shape
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Temporal self-attention: process each agent's trajectory
        x_temp = x.reshape(B * N, T, D)
        x_temp = self.temporal_transformer(x_temp)
        x_temp = x_temp.reshape(B, N, T, D)
        
        # Take last timestep
        x_agent = x_temp[:, :, -1, :]  # (B, N, D)
        
        # Agent-agent self-attention
        x_agent = self.agent_transformer(x_agent)
        
        # Cross-attention with ego if mask provided
        if ego_mask is not None:
            # ego_mask: (B, N) -> find ego indices
            ego_idx = ego_mask.float().argmax(dim=1)  # (B,)
            
            # Extract ego features
            ego_features = []
            for b in range(B):
                ego_features.append(x_agent[b, ego_idx[b]])
            ego_features = torch.stack(ego_features).unsqueeze(1)  # (B, 1, D)
            
            # Cross-attention: other agents attend to ego
            x_attended, _ = self.cross_attention(
                x_agent, ego_features, ego_features
            )
            x_agent = x_agent + x_attended
        
        output = self.output_proj(x_agent)
        return output


class MultiModalDecoder(nn.Module):
    """
    Multi-modal trajectory decoder.
    
    Predicts K different trajectory modes with probabilities for each agent.
    
    Args:
        hidden_size: Input hidden dimension
        num_modes: Number of trajectory modes (K)
        future_frames: Number of future timesteps to predict
        predict_yaw: Whether to predict heading angles
    """
    
    def __init__(self, hidden_size: int = 128, num_modes: int = 3,
                 future_frames: int = 30, predict_yaw: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_modes = num_modes
        self.future_frames = future_frames
        self.predict_yaw = predict_yaw
        
        output_dim = 3 if predict_yaw else 2  # x, y, [yaw]
        
        # Mode probability predictor
        self.mode_prob_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_modes)
        )
        
        # Trajectory predictor for each mode
        self.trajectory_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, future_frames * output_dim)
            ) for _ in range(num_modes)
        ])
        
        # Uncertainty predictor (log variance for each point)
        self.uncertainty_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, future_frames * 2)  # log_var_x, log_var_y
            ) for _ in range(num_modes)
        ])
        
    def forward(self, hidden: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Decode multi-modal trajectories.
        
        Args:
            hidden: (B, N, H) encoded agent features
            
        Returns:
            Dictionary containing:
                - trajectories: (B, N, K, T, 2) predicted trajectories
                - uncertainties: (B, N, K, T, 2) predicted uncertainties
                - mode_probs: (B, N, K) mode probabilities
        """
        B, N, H = hidden.shape
        K = self.num_modes
        T = self.future_frames
        
        # Predict mode probabilities
        mode_logits = self.mode_prob_net(hidden)  # (B, N, K)
        mode_probs = F.softmax(mode_logits, dim=-1)
        
        # Predict trajectories for each mode
        trajectories = []
        uncertainties = []
        
        for k in range(K):
            # Trajectory: (B, N, T*2) -> (B, N, T, 2)
            traj = self.trajectory_nets[k](hidden)
            traj = traj.view(B, N, T, 2)
            trajectories.append(traj)
            
            # Uncertainty: (B, N, T*2) -> (B, N, T, 2)
            unc = self.uncertainty_nets[k](hidden)
            unc = unc.view(B, N, T, 2)
            uncertainties.append(unc)
        
        # Stack modes
        trajectories = torch.stack(trajectories, dim=2)  # (B, N, K, T, 2)
        uncertainties = torch.stack(uncertainties, dim=2)  # (B, N, K, T, 2)
        
        return {
            'trajectories': trajectories,
            'uncertainties': uncertainties,
            'mode_probs': mode_probs
        }


class PredictionLoss(nn.Module):
    """
    Combined loss function for multi-modal trajectory prediction.
    
    Includes:
    - Negative log-likelihood for single trajectory
    - Mixture density loss for multi-modal prediction
    - Collision penalty for predicted trajectories
    
    Args:
        num_modes: Number of trajectory modes
        collision_weight: Weight for collision penalty
    """
    
    def __init__(self, num_modes: int = 3, collision_weight: float = 1.0):
        super().__init__()
        self.num_modes = num_modes
        self.collision_weight = collision_weight
        
    def nll_loss(self, pred: torch.Tensor, target: torch.Tensor,
                 uncertainty: torch.Tensor) -> torch.Tensor:
        """
        Negative log-likelihood loss for single trajectory.
        
        Args:
            pred: (B, N, T, 2) predicted trajectory
            target: (B, N, T, 2) ground truth trajectory
            uncertainty: (B, N, T, 2) log variance
            
        Returns:
            loss: Scalar NLL loss
        """
        # Convert log variance to standard deviation
        log_var = uncertainty
        std = torch.exp(0.5 * log_var)
        
        # NLL = 0.5 * (log(2*pi) + log(var) + (error^2 / var))
        error = pred - target
        nll = 0.5 * (
            math.log(2 * math.pi) + 
            log_var + 
            (error ** 2) / (std ** 2 + 1e-8)
        )
        
        return nll.mean()
    
    def mixture_density_loss(self, trajectories: torch.Tensor,
                             uncertainties: torch.Tensor,
                             mode_probs: torch.Tensor,
                             target: torch.Tensor) -> torch.Tensor:
        """
        Mixture density loss for multi-modal prediction.
        
        Uses "winner-takes-all" approach - only penalize best mode.
        
        Args:
            trajectories: (B, N, K, T, 2) predicted trajectories
            uncertainties: (B, N, K, T, 2) predicted uncertainties
            mode_probs: (B, N, K) mode probabilities
            target: (B, N, T, 2) ground truth trajectory
            
        Returns:
            loss: Scalar mixture density loss
        """
        B, N, K, T, _ = trajectories.shape
        
        # Expand target for all modes
        target_expanded = target.unsqueeze(2).expand(-1, -1, K, -1, -1)
        
        # Compute error for each mode
        error = trajectories - target_expanded  # (B, N, K, T, 2)
        
        # Compute negative log-likelihood for each mode
        log_var = uncertainties
        std = torch.exp(0.5 * log_var)
        
        mode_nll = 0.5 * (
            math.log(2 * math.pi) +
            log_var.sum(-1) +
            ((error ** 2) / (std ** 2 + 1e-8)).sum(-1)
        )  # (B, N, K, T)
        
        mode_nll = mode_nll.mean(-1)  # (B, N, K) - average over time
        
        # Add mode probability
        mode_nll = mode_nll - torch.log(mode_probs + 1e-8)
        
        # Winner-takes-all: use best mode
        best_mode_nll = mode_nll.min(dim=2)[0]  # (B, N)
        
        return best_mode_nll.mean()
    
    def collision_penalty(self, trajectories: torch.Tensor,
                          agent_masks: torch.Tensor) -> torch.Tensor:
        """
        Penalize predicted trajectories that collide.
        
        Args:
            trajectories: (B, N, K, T, 2) predicted trajectories
            agent_masks: (B, N) boolean mask for valid agents
            
        Returns:
            penalty: Scalar collision penalty
        """
        B, N, K, T, _ = trajectories.shape
        
        if N < 2:
            return torch.tensor(0.0, device=trajectories.device)
        
        penalty = 0.0
        collision_threshold = 2.0  # meters
        
        # Check each mode
        for k in range(K):
            traj_k = trajectories[:, :, k, :, :]  # (B, N, T, 2)
            
            # Check each pair of agents
            for i in range(N):
                for j in range(i + 1, N):
                    # Distance between agents at each timestep
                    dist = torch.norm(
                        traj_k[:, i] - traj_k[:, j], 
                        dim=-1
                    )  # (B, T)
                    
                    # Penalize distances below threshold
                    collision = F.relu(collision_threshold - dist)
                    penalty = penalty + collision.mean()
        
        return penalty * self.collision_weight / (K * max(1, N * (N - 1) // 2))
    
    def forward(self, predictions: Dict[str, torch.Tensor],
                target: torch.Tensor,
                agent_masks: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute combined prediction loss.
        
        Args:
            predictions: Dictionary with trajectories, uncertainties, mode_probs
            target: (B, N, T, 2) ground truth trajectories
            agent_masks: (B, N) valid agent mask
            
        Returns:
            Dictionary of losses
        """
        trajectories = predictions['trajectories']
        uncertainties = predictions['uncertainties']
        mode_probs = predictions['mode_probs']
        
        # Mixture density loss
        md_loss = self.mixture_density_loss(
            trajectories, uncertainties, mode_probs, target
        )
        
        # Collision penalty
        col_loss = self.collision_penalty(trajectories, agent_masks)
        
        # Total loss
        total_loss = md_loss + col_loss
        
        return {
            'total_loss': total_loss,
            'mixture_density_loss': md_loss,
            'collision_loss': col_loss
        }


class Prediction(nn.Module):
    """
    SYNAPSCAPE Prediction Agent - Multi-modal trajectory forecasting.
    
    "Mapping the Neural Road" - Predicts future trajectories of surrounding
    agents using Social LSTM and Transformer architectures with multi-modal
    intention prediction.
    
    Architecture:
        - Input: (B, T, N, F) agent histories
        - Embedding: F -> 64 dims
        - Social LSTM Encoder: 64 -> 128 hidden, 2 layers with social pooling
        - Transformer Alternative: Multi-head attention for interactions
        - Multi-modal Decoder: K=3 trajectory modes with probabilities
        - Output: (B, T_future, N, 2) trajectories with uncertainty
    
    Args:
        hidden_size: LSTM hidden dimension
        num_modes: Number of trajectory modes (K)
        use_transformer: Whether to use transformer interaction module
        config: Optional PredictionConfig object
    """
    
    def __init__(self, hidden_size: int = 128, num_modes: int = 3,
                 use_transformer: bool = False,
                 config: Optional[PredictionConfig] = None):
        super().__init__()
        
        self.config = config or PredictionConfig()
        self.hidden_size = hidden_size
        self.num_modes = num_modes
        self.use_transformer = use_transformer
        
        # Update config
        self.config.hidden_size = hidden_size
        self.config.num_modes = num_modes
        
        # Agent embedding
        self.embedding = AgentEmbedding(
            input_dim=self.config.num_features,
            embedding_dim=self.config.embedding_dim
        )
        
        # Encoder
        if use_transformer:
            self.transformer = TransformerInteraction(
                d_model=self.config.embedding_dim,
                num_heads=self.config.num_heads,
                num_layers=self.config.num_transformer_layers,
                dropout=self.config.dropout
            )
            # Project transformer output to hidden size
            self.encoder_proj = nn.Linear(
                self.config.embedding_dim, hidden_size
            )
        else:
            self.social_lstm = SocialLSTMEncoder(
                embedding_dim=self.config.embedding_dim,
                hidden_size=hidden_size,
                num_layers=self.config.num_layers,
                pool_size=self.config.pool_size,
                pool_radius=self.config.pool_radius
            )
        
        # Multi-modal decoder
        self.decoder = MultiModalDecoder(
            hidden_size=hidden_size,
            num_modes=num_modes,
            future_frames=self.config.future_frames,
            predict_yaw=self.config.predict_yaw
        )
        
        # Loss function
        self.criterion = PredictionLoss(num_modes=num_modes)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
    
    def predict_trajectories(
        self,
        agent_histories: torch.Tensor,
        ego_state: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Predict future trajectories for all agents.
        
        Args:
            agent_histories: (B, T, N, F) tensor where:
                - B: batch size
                - T: history frames (8)
                - N: number of agents
                - F: features (x, y, vx, vy, heading, bbox_w, bbox_h, class)
            ego_state: Optional (B, F) ego vehicle state
            
        Returns:
            Dictionary containing:
                - trajectories: (B, N, K, T_future, 2) predicted trajectories
                - uncertainties: (B, N, K, T_future, 2) predicted uncertainties
                - mode_probs: (B, N, K) mode probabilities
                - best_trajectories: (B, N, T_future, 2) best mode trajectories
        """
        B, T, N, F = agent_histories.shape
        
        # Extract positions for social pooling
        positions = agent_histories[:, :, :, :2]  # (B, T, N, 2)
        
        # Embed features
        embedded = self.embedding(agent_histories)  # (B, T, N, E)
        
        # Encode
        if self.use_transformer:
            # Transformer encoding - need to transpose to (B, N, T, E)
            embedded_t = embedded.permute(0, 2, 1, 3)  # (B, N, T, E)
            encoded = self.transformer(embedded_t)  # (B, N, E)
            hidden = self.encoder_proj(encoded)  # (B, N, H)
        else:
            # Social LSTM encoding
            hidden, _ = self.social_lstm(embedded, positions)  # (B, N, H)
        
        # Decode multi-modal trajectories
        predictions = self.decoder(hidden)
        
        # Select best mode (highest probability)
        best_mode_idx = predictions['mode_probs'].argmax(dim=2)  # (B, N)
        
        # Gather best trajectories
        B_idx = torch.arange(B, device=agent_histories.device).view(B, 1).expand(B, N)
        N_idx = torch.arange(N, device=agent_histories.device).view(1, N).expand(B, N)
        
        best_trajectories = predictions['trajectories'][
            B_idx, N_idx, best_mode_idx
        ]  # (B, N, T_future, 2)
        
        predictions['best_trajectories'] = best_trajectories
        predictions['best_mode_idx'] = best_mode_idx
        
        return predictions
    
    def social_pooling(self, hidden_states: torch.Tensor,
                       positions: torch.Tensor) -> torch.Tensor:
        """
        Aggregate neighbor information using social pooling.
        
        Args:
            hidden_states: (B, N, H) LSTM hidden states
            positions: (B, N, 2) agent positions
            
        Returns:
            pooled: (B, N, H) socially pooled features
        """
        if self.use_transformer:
            raise ValueError("Social pooling not available when using transformer")
        
        return self.social_lstm.social_pool(hidden_states, positions)
    
    def compute_uncertainty(self, trajectory: torch.Tensor,
                           hidden: torch.Tensor) -> torch.Tensor:
        """
        Compute covariance matrices for predicted trajectory points.
        
        Args:
            trajectory: (B, N, T, 2) predicted trajectory
            hidden: (B, N, H) hidden states
            
        Returns:
            covariance: (B, N, T, 2, 2) covariance matrices
        """
        B, N, T, _ = trajectory.shape
        
        # Get uncertainty predictions from decoder
        predictions = self.decoder(hidden)
        uncertainties = predictions['uncertainties']  # (B, N, K, T, 2)
        
        # Use best mode uncertainty
        best_mode_idx = predictions['mode_probs'].argmax(dim=2)
        B_idx = torch.arange(B, device=trajectory.device).view(B, 1).expand(B, N)
        N_idx = torch.arange(N, device=trajectory.device).view(1, N).expand(B, N)
        
        best_uncertainty = uncertainties[B_idx, N_idx, best_mode_idx]  # (B, N, T, 2)
        
        # Convert log variance to covariance matrices
        var = torch.exp(best_uncertainty)  # (B, N, T, 2)
        
        # Create diagonal covariance matrices
        cov = torch.zeros(B, N, T, 2, 2, device=trajectory.device)
        cov[:, :, :, 0, 0] = var[:, :, :, 0]  # var_x
        cov[:, :, :, 1, 1] = var[:, :, :, 1]  # var_y
        
        return cov
    
    def train_step(self, batch: Dict[str, torch.Tensor],
                   optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        """
        Perform a single training step.
        
        Args:
            batch: Dictionary containing:
                - agent_histories: (B, T, N, F) agent history
                - future_trajectories: (B, N, T_future, 2) ground truth
                - agent_masks: (B, N) valid agent mask
            optimizer: PyTorch optimizer
            
        Returns:
            Dictionary of loss values
        """
        self.train()
        optimizer.zero_grad()
        
        # Forward pass
        predictions = self.predict_trajectories(batch['agent_histories'])
        
        # Compute loss
        losses = self.criterion(
            predictions,
            batch['future_trajectories'],
            batch['agent_masks']
        )
        
        # Backward pass
        losses['total_loss'].backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        
        # Optimizer step
        optimizer.step()
        
        # Return loss values as floats
        return {k: v.item() for k, v in losses.items()}
    
    def forward(self, agent_histories: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass for prediction.
        
        Args:
            agent_histories: (B, T, N, F) agent histories
            
        Returns:
            Predictions dictionary
        """
        return self.predict_trajectories(agent_histories)
    
    def get_attention_weights(self, agent_histories: torch.Tensor) -> torch.Tensor:
        """
        Extract attention weights from transformer (if used).
        
        Args:
            agent_histories: (B, T, N, F) agent histories
            
        Returns:
            attention_weights: (B, num_heads, N, N) attention weights
        """
        if not self.use_transformer:
            raise ValueError("Attention weights only available with transformer")
        
        B, T, N, F = agent_histories.shape
        
        # Embed and encode
        embedded = self.embedding(agent_histories)
        
        # Get last timestep
        x = embedded[:, :, -1, :]  # (B, N, E)
        
        # Use agent transformer's self-attention
        # This is a simplified version - full implementation would hook into attention
        x = self.transformer.agent_transformer(x)
        
        # Return placeholder - actual implementation would require attention hook
        return torch.ones(B, self.config.num_heads, N, N, device=agent_histories.device)


class TrajectoryPostProcessor:
    """
    Post-processing utilities for predicted trajectories.
    
    Provides methods for smoothing, filtering, and converting
    trajectory representations.
    """
    
    @staticmethod
    def smooth_trajectory(trajectory: torch.Tensor,
                         window_size: int = 3) -> torch.Tensor:
        """
        Apply moving average smoothing to trajectory.
        
        Args:
            trajectory: (..., T, 2) trajectory points
            window_size: Smoothing window size
            
        Returns:
            smoothed: (..., T, 2) smoothed trajectory
        """
        if window_size <= 1:
            return trajectory
        
        original_shape = trajectory.shape
        T = original_shape[-2]
        
        # Flatten batch dimensions: (..., T, 2) -> (-1, T, 2)
        trajectory_flat = trajectory.reshape(-1, T, 2)
        B_flat = trajectory_flat.shape[0]
        
        # Pad for valid convolution
        pad = window_size // 2
        padded = F.pad(trajectory_flat, (0, 0, pad, pad), mode='replicate')
        
        # Create averaging kernel
        kernel = torch.ones(window_size, device=trajectory.device) / window_size
        kernel = kernel.view(1, 1, -1)  # (1, 1, window_size)
        
        # Apply convolution to each dimension
        # Input: (B, C, L) where C=1, L=T+2*pad
        smoothed_x = F.conv1d(
            padded[..., 0].unsqueeze(1),  # (B, 1, T+2*pad)
            kernel,
            padding=0
        ).squeeze(1)  # (B, T)
        
        smoothed_y = F.conv1d(
            padded[..., 1].unsqueeze(1),
            kernel,
            padding=0
        ).squeeze(1)
        
        # Stack and reshape back
        smoothed = torch.stack([smoothed_x, smoothed_y], dim=-1)  # (B, T, 2)
        smoothed = smoothed.reshape(original_shape)
        
        return smoothed
    
    @staticmethod
    def trajectory_to_velocity(trajectory: torch.Tensor,
                               dt: float = 0.1) -> torch.Tensor:
        """
        Convert trajectory to velocity profile.
        
        Args:
            trajectory: (..., T, 2) trajectory points
            dt: Time step in seconds
            
        Returns:
            velocity: (..., T-1, 2) velocity vectors
        """
        return torch.diff(trajectory, dim=-2) / dt
    
    @staticmethod
    def compute_trajectory_curvature(trajectory: torch.Tensor) -> torch.Tensor:
        """
        Compute curvature at each point along trajectory.
        
        Args:
            trajectory: (..., T, 2) trajectory points
            
        Returns:
            curvature: (..., T) curvature values
        """
        # Compute first and second derivatives
        first_deriv = torch.diff(trajectory, dim=-2, prepend=trajectory[..., :1, :])
        second_deriv = torch.diff(first_deriv, dim=-2, prepend=first_deriv[..., :1, :])
        
        # Curvature = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
        numerator = torch.abs(
            first_deriv[..., 0] * second_deriv[..., 1] - 
            first_deriv[..., 1] * second_deriv[..., 0]
        )
        denominator = (first_deriv[..., 0]**2 + first_deriv[..., 1]**2)**1.5 + 1e-8
        
        return numerator / denominator


# =============================================================================
# Factory function for easy model creation
# =============================================================================

def create_prediction_model(
    model_type: str = 'social_lstm',
    hidden_size: int = 128,
    num_modes: int = 3,
    **kwargs
) -> Prediction:
    """
    Factory function to create prediction models.
    
    Args:
        model_type: 'social_lstm' or 'transformer'
        hidden_size: Hidden dimension
        num_modes: Number of trajectory modes
        **kwargs: Additional config parameters
        
    Returns:
        Prediction model instance
    """
    config = PredictionConfig(**kwargs)
    use_transformer = (model_type == 'transformer')
    
    return Prediction(
        hidden_size=hidden_size,
        num_modes=num_modes,
        use_transformer=use_transformer,
        config=config
    )


# =============================================================================
# Example usage and testing
# =============================================================================

if __name__ == '__main__':
    # Test the prediction model
    print("=" * 60)
    print("SYNAPSCAPE Prediction Agent - Test")
    print("Tagline: 'Mapping the Neural Road'")
    print("=" * 60)
    
    # Configuration
    batch_size = 2
    num_agents = 5
    history_frames = 8
    future_frames = 30
    num_features = 8
    
    # Create model
    model = create_prediction_model(
        model_type='social_lstm',
        hidden_size=128,
        num_modes=3
    )
    
    print(f"\nModel created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Create dummy input
    agent_histories = torch.randn(batch_size, history_frames, num_agents, num_features)
    
    # Forward pass
    with torch.no_grad():
        predictions = model.predict_trajectories(agent_histories)
    
    print(f"\nInput shape: {agent_histories.shape}")
    print(f"Output trajectories shape: {predictions['trajectories'].shape}")
    print(f"Output uncertainties shape: {predictions['uncertainties'].shape}")
    print(f"Mode probabilities shape: {predictions['mode_probs'].shape}")
    print(f"Best trajectories shape: {predictions['best_trajectories'].shape}")
    
    # Test training step
    batch = {
        'agent_histories': agent_histories,
        'future_trajectories': torch.randn(batch_size, num_agents, future_frames, 2),
        'agent_masks': torch.ones(batch_size, num_agents, dtype=torch.bool)
    }
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = model.train_step(batch, optimizer)
    
    print(f"\nTraining losses:")
    for name, value in losses.items():
        print(f"  {name}: {value:.4f}")
    
    # Test uncertainty computation
    hidden = torch.randn(batch_size, num_agents, 128)
    trajectory = torch.randn(batch_size, num_agents, future_frames, 2)
    cov = model.compute_uncertainty(trajectory, hidden)
    print(f"\nCovariance matrices shape: {cov.shape}")
    
    # Test post-processing
    smoothed = TrajectoryPostProcessor.smooth_trajectory(trajectory)
    velocity = TrajectoryPostProcessor.trajectory_to_velocity(trajectory)
    curvature = TrajectoryPostProcessor.compute_trajectory_curvature(trajectory)
    
    print(f"Smoothed trajectory shape: {smoothed.shape}")
    print(f"Velocity profile shape: {velocity.shape}")
    print(f"Curvature shape: {curvature.shape}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
