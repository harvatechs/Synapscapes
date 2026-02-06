"""
SYNAPSCAPE Decision Agent - "Mapping the Neural Road"

PPO-based decision making agent for autonomous driving.
Implements Actor-Critic architecture with auxiliary tasks for
improved representation learning.

Author: SYNAPSCAPE Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Tuple, Dict, List, Optional, Union
import os
import pickle


class SharedEncoder(nn.Module):
    """
    Shared encoder for processing BEV (Bird's Eye View) images,
    vehicle state, and perception features.
    
    Architecture:
        - Conv layers: [32, 64, 128, 256] channels, 3x3 kernels, stride 2
        - Flatten + FC to 512 dimensions
    """
    
    def __init__(
        self,
        bev_channels: int = 3,
        bev_size: int = 256,
        vehicle_state_dim: int = 10,
        perception_dim: int = 256
    ):
        """
        Initialize the shared encoder.
        
        Args:
            bev_channels: Number of channels in BEV image (default: 3)
            bev_size: Size of BEV image (default: 256x256)
            vehicle_state_dim: Dimension of vehicle state vector (default: 10)
            perception_dim: Dimension of perception features (default: 256)
        """
        super(SharedEncoder, self).__init__()
        
        self.bev_channels = bev_channels
        self.bev_size = bev_size
        self.vehicle_state_dim = vehicle_state_dim
        self.perception_dim = perception_dim
        
        # Convolutional layers for BEV processing
        # Input: (B, bev_channels, 256, 256)
        self.conv1 = nn.Conv2d(bev_channels, 32, kernel_size=3, stride=2, padding=1)
        # Output: (B, 32, 128, 128)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        # Output: (B, 64, 64, 64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        # Output: (B, 128, 32, 32)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        # Output: (B, 256, 16, 16)
        
        # Batch normalization for stability
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Calculate flattened conv output size
        # After 4 stride-2 convs: 256 / 2^4 = 16
        self.conv_output_size = 256 * 16 * 16  # 65536
        
        # Fully connected layers
        self.fc_visual = nn.Linear(self.conv_output_size, 512)
        self.fc_state = nn.Linear(vehicle_state_dim, 128)
        self.fc_perception = nn.Linear(perception_dim, 128)
        
        # Final fusion layer
        self.fc_fusion = nn.Linear(512 + 128 + 128, 512)
        
        # Layer normalization for stability
        self.ln_visual = nn.LayerNorm(512)
        self.ln_fusion = nn.LayerNorm(512)
        
    def forward(
        self,
        bev: torch.Tensor,
        vehicle_state: torch.Tensor,
        perception_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through the encoder.
        
        Args:
            bev: Bird's Eye View image tensor (B, C, H, W)
            vehicle_state: Vehicle state vector (B, vehicle_state_dim)
            perception_features: Optional perception features (B, perception_dim)
        
        Returns:
            Encoded state representation (B, 512)
        """
        batch_size = bev.size(0)
        
        # Process BEV through convolutional layers
        x = F.relu(self.bn1(self.conv1(bev)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        
        # Flatten conv output
        x = x.view(batch_size, -1)
        visual_features = F.relu(self.ln_visual(self.fc_visual(x)))
        
        # Process vehicle state
        state_features = F.relu(self.fc_state(vehicle_state))
        
        # Process perception features (or use zeros if not provided)
        if perception_features is None:
            perception_features = torch.zeros(
                batch_size, self.perception_dim,
                device=bev.device, dtype=bev.dtype
            )
        perception_encoded = F.relu(self.fc_perception(perception_features))
        
        # Fusion
        fused = torch.cat([visual_features, state_features, perception_encoded], dim=1)
        encoded = F.relu(self.ln_fusion(self.fc_fusion(fused)))
        
        return encoded


class ActorNetwork(nn.Module):
    """
    Actor network (policy) for continuous action generation.
    
    Outputs:
        - Steering: tanh activation, range [-1, 1]
        - Throttle: sigmoid activation, range [0, 1]
        - Brake: sigmoid activation, range [0, 1]
    
    Architecture: 512 → 256 → 3 outputs
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        action_dim: int = 3
    ):
        """
        Initialize the actor network.
        
        Args:
            input_dim: Input dimension from encoder (default: 512)
            hidden_dim: Hidden layer dimension (default: 256)
            action_dim: Number of action dimensions (default: 3)
        """
        super(ActorNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        
        # Main network
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Output heads for each action component
        self.steering_head = nn.Linear(hidden_dim, 1)
        self.throttle_head = nn.Linear(hidden_dim, 1)
        self.brake_head = nn.Linear(hidden_dim, 1)
        
        # Learned log standard deviations for each action
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        
        # Layer normalization
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, encoded_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through actor network.
        
        Args:
            encoded_state: Encoded state from shared encoder (B, 512)
        
        Returns:
            Tuple of (action_means, log_std)
                - action_means: (B, 3) tensor of [steering, throttle, brake]
                - log_std: (3,) learned log standard deviations
        """
        x = F.relu(self.ln1(self.fc1(encoded_state)))
        x = F.relu(self.ln2(self.fc2(x)))
        
        # Compute action means with appropriate activations
        steering = torch.tanh(self.steering_head(x))  # [-1, 1]
        throttle = torch.sigmoid(self.throttle_head(x))  # [0, 1]
        brake = torch.sigmoid(self.brake_head(x))  # [0, 1]
        
        # Concatenate action means
        action_means = torch.cat([steering, throttle, brake], dim=1)
        
        return action_means, self.log_std


class CriticNetwork(nn.Module):
    """
    Critic network (value function) for state value estimation.
    
    Architecture: 512 → 256 → 1 output (state value)
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256
    ):
        """
        Initialize the critic network.
        
        Args:
            input_dim: Input dimension from encoder (default: 512)
            hidden_dim: Hidden layer dimension (default: 256)
        """
        super(CriticNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Value network
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.value_head = nn.Linear(hidden_dim, 1)
        
        # Layer normalization
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through critic network.
        
        Args:
            encoded_state: Encoded state from shared encoder (B, 512)
        
        Returns:
            State value estimate (B, 1)
        """
        x = F.relu(self.ln1(self.fc1(encoded_state)))
        x = F.relu(self.ln2(self.fc2(x)))
        value = self.value_head(x)
        
        return value


class AuxiliaryHeads(nn.Module):
    """
    Auxiliary task heads for improved representation learning.
    
    Tasks:
        - Depth prediction: Predict depth map from BEV
        - Semantic segmentation: Predict semantic classes
        - Next frame prediction: Predict next BEV frame
    """
    
    def __init__(
        self,
        encoded_dim: int = 512,
        bev_channels: int = 3,
        bev_size: int = 256,
        num_semantic_classes: int = 10
    ):
        """
        Initialize auxiliary heads.
        
        Args:
            encoded_dim: Dimension of encoded state (default: 512)
            bev_channels: Number of BEV channels (default: 3)
            bev_size: Size of BEV image (default: 256)
            num_semantic_classes: Number of semantic classes (default: 10)
        """
        super(AuxiliaryHeads, self).__init__()
        
        self.encoded_dim = encoded_dim
        self.bev_channels = bev_channels
        self.bev_size = bev_size
        self.num_semantic_classes = num_semantic_classes
        
        # Compute intermediate size after convolutions
        self.intermediate_size = bev_size // 16  # After 4 stride-2 convs
        
        # Depth prediction head
        self.depth_decoder = nn.Sequential(
            nn.Linear(encoded_dim, 256 * self.intermediate_size * self.intermediate_size),
            nn.Unflatten(1, (256, self.intermediate_size, self.intermediate_size)),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()  # Depth in [0, 1]
        )
        
        # Semantic segmentation head
        self.segmentation_decoder = nn.Sequential(
            nn.Linear(encoded_dim, 256 * self.intermediate_size * self.intermediate_size),
            nn.Unflatten(1, (256, self.intermediate_size, self.intermediate_size)),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, num_semantic_classes, kernel_size=4, stride=2, padding=1)
            # No activation - use CrossEntropyLoss which applies softmax internally
        )
        
        # Next frame prediction head
        self.frame_predictor = nn.Sequential(
            nn.Linear(encoded_dim, 256 * self.intermediate_size * self.intermediate_size),
            nn.Unflatten(1, (256, self.intermediate_size, self.intermediate_size)),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, bev_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()  # Pixel values in [0, 1]
        )
        
    def forward(self, encoded_state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through all auxiliary heads.
        
        Args:
            encoded_state: Encoded state from shared encoder (B, 512)
        
        Returns:
            Dictionary with auxiliary predictions:
                - 'depth': Predicted depth map (B, 1, H, W)
                - 'segmentation': Semantic logits (B, num_classes, H, W)
                - 'next_frame': Predicted next frame (B, C, H, W)
        """
        return {
            'depth': self.depth_decoder(encoded_state),
            'segmentation': self.segmentation_decoder(encoded_state),
            'next_frame': self.frame_predictor(encoded_state)
        }


class PPOAgent(nn.Module):
    """
    PPO (Proximal Policy Optimization) Agent for autonomous driving.
    
    SYNAPSCAPE: "Mapping the Neural Road"
    
    Implements:
        - Actor-Critic architecture with shared encoder
        - PPO clipped surrogate objective
        - GAE (Generalized Advantage Estimation)
        - Auxiliary tasks for representation learning
        - Gaussian action distribution for continuous control
    
    Hyperparameters:
        - Clip ratio (ε): 0.2
        - Discount factor (γ): 0.99
        - GAE lambda (λ): 0.95
        - Value loss coefficient (c1): 0.5
        - Entropy coefficient (c2): 0.01
    """
    
    def __init__(
        self,
        state_dim: int = 10,
        action_dim: int = 3,
        bev_channels: int = 3,
        bev_size: int = 256,
        perception_dim: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        num_semantic_classes: int = 10,
        device: str = 'auto'
    ):
        """
        Initialize the PPO Agent.
        
        Args:
            state_dim: Dimension of vehicle state (default: 10)
            action_dim: Dimension of action space (default: 3)
            bev_channels: Number of BEV channels (default: 3)
            bev_size: Size of BEV image (default: 256)
            perception_dim: Dimension of perception features (default: 256)
            lr: Learning rate (default: 3e-4)
            gamma: Discount factor for rewards (default: 0.99)
            gae_lambda: Lambda for GAE (default: 0.95)
            clip_ratio: PPO clip ratio ε (default: 0.2)
            value_coef: Value loss coefficient c1 (default: 0.5)
            entropy_coef: Entropy bonus coefficient c2 (default: 0.01)
            num_semantic_classes: Number of semantic classes (default: 10)
            device: Device to run on ('cuda', 'cpu', or 'auto')
        """
        super(PPOAgent, self).__init__()
        
        # Store hyperparameters
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.bev_channels = bev_channels
        self.bev_size = bev_size
        self.perception_dim = perception_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Build networks
        self.encoder = SharedEncoder(
            bev_channels=bev_channels,
            bev_size=bev_size,
            vehicle_state_dim=state_dim,
            perception_dim=perception_dim
        ).to(self.device)
        
        self.actor = ActorNetwork(
            input_dim=512,
            hidden_dim=256,
            action_dim=action_dim
        ).to(self.device)
        
        self.critic = CriticNetwork(
            input_dim=512,
            hidden_dim=256
        ).to(self.device)
        
        self.auxiliary_heads = AuxiliaryHeads(
            encoded_dim=512,
            bev_channels=bev_channels,
            bev_size=bev_size,
            num_semantic_classes=num_semantic_classes
        ).to(self.device)
        
        # Optimizer for all parameters
        self.optimizer = optim.Adam(
            self.parameters(),
            lr=lr,
            eps=1e-5  # For numerical stability
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=1000,
            gamma=0.95
        )
        
        # Training statistics
        self.training_stats = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
            'total_loss': [],
            'approx_kl': [],
            'clip_fraction': []
        }
        
    def forward(
        self,
        bev: torch.Tensor,
        vehicle_state: torch.Tensor,
        perception_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass through all networks.
        
        Args:
            bev: Bird's Eye View image (B, C, H, W)
            vehicle_state: Vehicle state vector (B, state_dim)
            perception_features: Optional perception features (B, perception_dim)
        
        Returns:
            Dictionary containing:
                - 'encoded_state': Encoded state representation
                - 'action_means': Mean actions from actor
                - 'log_std': Log standard deviations
                - 'value': State value estimate
                - 'auxiliary': Auxiliary task predictions
        """
        # Encode state
        encoded_state = self.encoder(bev, vehicle_state, perception_features)
        
        # Get action distribution parameters
        action_means, log_std = self.actor(encoded_state)
        
        # Get value estimate
        value = self.critic(encoded_state)
        
        # Get auxiliary predictions
        auxiliary = self.auxiliary_heads(encoded_state)
        
        return {
            'encoded_state': encoded_state,
            'action_means': action_means,
            'log_std': log_std,
            'value': value,
            'auxiliary': auxiliary
        }
    
    def select_action(
        self,
        state: Dict[str, np.ndarray],
        deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """
        Select an action given the current state.
        
        Args:
            state: Dictionary containing:
                - 'bev': BEV image (C, H, W) or (H, W, C)
                - 'vehicle_state': Vehicle state vector (state_dim,)
                - 'perception_features': Optional perception features (perception_dim,)
            deterministic: If True, return mean action (no sampling)
        
        Returns:
            Tuple of (action, log_prob, value)
                - action: Selected action (action_dim,)
                - log_prob: Log probability of action
                - value: Estimated state value
        """
        self.eval()
        
        with torch.no_grad():
            # Prepare inputs
            bev = torch.from_numpy(state['bev']).float().unsqueeze(0).to(self.device)
            
            # Handle different channel orderings
            if bev.dim() == 3:
                bev = bev.permute(2, 0, 1).unsqueeze(0)
            elif bev.dim() == 4 and bev.shape[-1] == self.bev_channels:
                bev = bev.permute(0, 3, 1, 2)
            
            vehicle_state = torch.from_numpy(state['vehicle_state']).float().unsqueeze(0).to(self.device)
            
            perception_features = None
            if 'perception_features' in state and state['perception_features'] is not None:
                perception_features = torch.from_numpy(
                    state['perception_features']
                ).float().unsqueeze(0).to(self.device)
            
            # Forward pass
            outputs = self.forward(bev, vehicle_state, perception_features)
            action_means = outputs['action_means']
            log_std = outputs['log_std']
            value = outputs['value']
            
            # Create action distribution
            std = torch.exp(log_std)
            dist = Normal(action_means, std)
            
            # Sample or use mean
            if deterministic:
                action = action_means
            else:
                action = dist.sample()
            
            # Compute log probability
            log_prob = dist.log_prob(action).sum(dim=-1)
            
            # Clamp actions to valid ranges
            action = action.squeeze(0).cpu().numpy()
            action[0] = np.clip(action[0], -1, 1)  # Steering
            action[1] = np.clip(action[1], 0, 1)   # Throttle
            action[2] = np.clip(action[2], 0, 1)   # Brake
        
        return action, log_prob.item(), value.item()
    
    def evaluate(
        self,
        states: Dict[str, torch.Tensor],
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions given states.
        
        Used during PPO update to compute log probabilities,
        values, and entropy for given state-action pairs.
        
        Args:
            states: Dictionary containing batched states:
                - 'bev': BEV images (B, C, H, W)
                - 'vehicle_state': Vehicle states (B, state_dim)
                - 'perception_features': Optional (B, perception_dim)
            actions: Actions to evaluate (B, action_dim)
        
        Returns:
            Tuple of (log_probs, values, entropy)
                - log_probs: Log probabilities of actions (B,)
                - values: State value estimates (B, 1)
                - entropy: Action distribution entropy (B,)
        """
        # Forward pass
        outputs = self.forward(
            states['bev'],
            states['vehicle_state'],
            states.get('perception_features')
        )
        
        action_means = outputs['action_means']
        log_std = outputs['log_std']
        values = outputs['value']
        
        # Create distribution
        std = torch.exp(log_std)
        dist = Normal(action_means, std)
        
        # Compute log probabilities
        log_probs = dist.log_prob(actions).sum(dim=-1)
        
        # Compute entropy
        entropy = dist.entropy().sum(dim=-1)
        
        return log_probs, values, entropy
    
    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_value: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        GAE formula: A_t = Σ(γλ)^l * δ_{t+l}
        where δ_t = r_t + γV(s_{t+1}) - V(s_t)
        
        Args:
            rewards: Array of rewards (T,)
            values: Array of state values (T,)
            dones: Array of done flags (T,)
            next_value: Value of next state after trajectory (default: 0.0)
        
        Returns:
            Tuple of (advantages, returns)
                - advantages: Advantage estimates (T,)
                - returns: Target values for critic (T,)
        """
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        
        # Compute advantages in reverse
        for t in reversed(range(T)):
            if t == T - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            # TD error
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            
            # GAE
            last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae
        
        # Compute returns (advantages + values)
        returns = advantages + values
        
        return advantages, returns
    
    def update(
        self,
        states: Dict[str, torch.Tensor],
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        epochs: int = 4,
        batch_size: int = 64,
        aux_targets: Optional[Dict[str, torch.Tensor]] = None,
        aux_coef: float = 0.1
    ) -> Dict[str, float]:
        """
        Perform PPO update on collected experience.
        
        Implements the PPO clipped surrogate objective:
            L^CLIP = E[min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)]
        
        Total loss:
            L = L^CLIP - c1 * L^VF + c2 * H
        
        Args:
            states: Dictionary of batched states
            actions: Actions taken (B, action_dim)
            old_log_probs: Log probabilities from old policy (B,)
            advantages: Advantage estimates (B,)
            returns: Target returns for value function (B,)
            epochs: Number of optimization epochs (default: 4)
            batch_size: Minibatch size (default: 64)
            aux_targets: Optional auxiliary task targets
            aux_coef: Coefficient for auxiliary losses (default: 0.1)
        
        Returns:
            Dictionary of training statistics
        """
        self.train()
        
        batch_size_total = actions.size(0)
        num_batches = (batch_size_total + batch_size - 1) // batch_size
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Training metrics
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_aux_loss = 0.0
        total_loss_sum = 0.0
        total_approx_kl = 0.0
        total_clip_fraction = 0.0
        num_updates = 0
        
        for epoch in range(epochs):
            # Shuffle data
            indices = torch.randperm(batch_size_total)
            
            for start_idx in range(0, batch_size_total, batch_size):
                end_idx = min(start_idx + batch_size, batch_size_total)
                batch_indices = indices[start_idx:end_idx]
                
                # Get batch data
                batch_states = {
                    'bev': states['bev'][batch_indices],
                    'vehicle_state': states['vehicle_state'][batch_indices]
                }
                if 'perception_features' in states:
                    batch_states['perception_features'] = states['perception_features'][batch_indices]
                
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Forward pass
                outputs = self.forward(
                    batch_states['bev'],
                    batch_states['vehicle_state'],
                    batch_states.get('perception_features')
                )
                
                action_means = outputs['action_means']
                log_std = outputs['log_std']
                values = outputs['value']
                
                # Create distribution
                std = torch.exp(log_std)
                dist = Normal(action_means, std)
                
                # Compute new log probabilities
                new_log_probs = dist.log_prob(batch_actions).sum(dim=-1)
                
                # Compute entropy
                entropy = dist.entropy().sum(dim=-1).mean()
                
                # PPO clipped surrogate loss
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss (MSE)
                value_loss = F.mse_loss(values.squeeze(), batch_returns)
                
                # Auxiliary losses
                aux_loss = 0.0
                if aux_targets is not None:
                    # Depth prediction loss
                    if 'depth' in aux_targets:
                        depth_pred = outputs['auxiliary']['depth']
                        depth_target = aux_targets['depth'][batch_indices]
                        aux_loss += F.mse_loss(depth_pred, depth_target)
                    
                    # Segmentation loss
                    if 'segmentation' in aux_targets:
                        seg_pred = outputs['auxiliary']['segmentation']
                        seg_target = aux_targets['segmentation'][batch_indices]
                        aux_loss += F.cross_entropy(seg_pred, seg_target)
                    
                    # Next frame prediction loss
                    if 'next_frame' in aux_targets:
                        frame_pred = outputs['auxiliary']['next_frame']
                        frame_target = aux_targets['next_frame'][batch_indices]
                        aux_loss += F.mse_loss(frame_pred, frame_target)
                
                # Total loss
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy
                    + aux_coef * aux_loss
                )
                
                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)
                
                self.optimizer.step()
                
                # Track metrics
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - ratio.log()).mean().item()
                    clip_fraction = ((ratio - 1).abs() > self.clip_ratio).float().mean().item()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                total_aux_loss += aux_loss if isinstance(aux_loss, float) else aux_loss.item()
                total_loss_sum += loss.item()
                total_approx_kl += approx_kl
                total_clip_fraction += clip_fraction
                num_updates += 1
        
        # Update learning rate
        self.scheduler.step()
        
        # Compute averages
        avg_policy_loss = total_policy_loss / num_updates
        avg_value_loss = total_value_loss / num_updates
        avg_entropy = total_entropy / num_updates
        avg_aux_loss = total_aux_loss / num_updates
        avg_total_loss = total_loss_sum / num_updates
        avg_approx_kl = total_approx_kl / num_updates
        avg_clip_fraction = total_clip_fraction / num_updates
        
        # Store statistics
        self.training_stats['policy_loss'].append(avg_policy_loss)
        self.training_stats['value_loss'].append(avg_value_loss)
        self.training_stats['entropy'].append(avg_entropy)
        self.training_stats['total_loss'].append(avg_total_loss)
        self.training_stats['approx_kl'].append(avg_approx_kl)
        self.training_stats['clip_fraction'].append(avg_clip_fraction)
        
        return {
            'policy_loss': avg_policy_loss,
            'value_loss': avg_value_loss,
            'entropy': avg_entropy,
            'aux_loss': avg_aux_loss,
            'total_loss': avg_total_loss,
            'approx_kl': avg_approx_kl,
            'clip_fraction': avg_clip_fraction,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
    
    def save(self, path: str) -> None:
        """
        Save the agent's state to disk.
        
        Args:
            path: Directory path to save the model
        """
        os.makedirs(path, exist_ok=True)
        
        # Save model state dict
        model_path = os.path.join(path, 'model.pt')
        torch.save({
            'encoder': self.encoder.state_dict(),
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'auxiliary_heads': self.auxiliary_heads.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict()
        }, model_path)
        
        # Save hyperparameters and stats
        config_path = os.path.join(path, 'config.pkl')
        with open(config_path, 'wb') as f:
            pickle.dump({
                'state_dim': self.state_dim,
                'action_dim': self.action_dim,
                'bev_channels': self.bev_channels,
                'bev_size': self.bev_size,
                'perception_dim': self.perception_dim,
                'gamma': self.gamma,
                'gae_lambda': self.gae_lambda,
                'clip_ratio': self.clip_ratio,
                'value_coef': self.value_coef,
                'entropy_coef': self.entropy_coef,
                'training_stats': self.training_stats
            }, f)
        
        print(f"SYNAPSCAPE Agent saved to {path}")
    
    def load(self, path: str) -> None:
        """
        Load the agent's state from disk.
        
        Args:
            path: Directory path to load the model from
        """
        # Load model state dict
        model_path = os.path.join(path, 'model.pt')
        checkpoint = torch.load(model_path, map_location=self.device)
        
        self.encoder.load_state_dict(checkpoint['encoder'])
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.auxiliary_heads.load_state_dict(checkpoint['auxiliary_heads'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        
        # Load hyperparameters and stats
        config_path = os.path.join(path, 'config.pkl')
        with open(config_path, 'rb') as f:
            config = pickle.load(f)
            self.training_stats = config.get('training_stats', self.training_stats)
        
        print(f"SYNAPSCAPE Agent loaded from {path}")
    
    def get_training_stats(self) -> Dict[str, List[float]]:
        """
        Get training statistics.
        
        Returns:
            Dictionary of training statistics
        """
        return self.training_stats.copy()
    
    def reset_training_stats(self) -> None:
        """Reset training statistics."""
        self.training_stats = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
            'total_loss': [],
            'approx_kl': [],
            'clip_fraction': []
        }


class Decision:
    """
    SYNAPSCAPE Decision Agent - Main interface for autonomous driving.
    
    "Mapping the Neural Road"
    
    This class provides a simplified interface to the PPO agent
    for integration with the SYNAPSCAPE autonomous driving stack.
    """
    
    def __init__(
        self,
        state_dim: int = 10,
        action_dim: int = 3,
        lr: float = 3e-4,
        device: str = 'auto'
    ):
        """
        Initialize the Decision agent.
        
        Args:
            state_dim: Dimension of vehicle state (default: 10)
            action_dim: Dimension of action space (default: 3)
            lr: Learning rate (default: 3e-4)
            device: Device to run on ('cuda', 'cpu', or 'auto')
        """
        self.agent = PPOAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            lr=lr,
            device=device
        )
        
        print("=" * 60)
        print("SYNAPSCAPE Decision Agent Initialized")
        print("Tagline: 'Mapping the Neural Road'")
        print("=" * 60)
        print(f"State dim: {state_dim}")
        print(f"Action dim: {action_dim}")
        print(f"Learning rate: {lr}")
        print(f"Device: {self.agent.device}")
        print("=" * 60)
    
    def select_action(
        self,
        state: Dict[str, np.ndarray],
        deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """
        Select an action given the current state.
        
        Args:
            state: Dictionary containing:
                - 'bev': BEV image (C, H, W) or (H, W, C)
                - 'vehicle_state': Vehicle state vector (state_dim,)
                - 'perception_features': Optional perception features
            deterministic: If True, return mean action (no sampling)
        
        Returns:
            Tuple of (action, log_prob, value)
        """
        return self.agent.select_action(state, deterministic)
    
    def evaluate(
        self,
        states: Dict[str, torch.Tensor],
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions given states.
        
        Args:
            states: Dictionary containing batched states
            actions: Actions to evaluate (B, action_dim)
        
        Returns:
            Tuple of (log_probs, values, entropy)
        """
        return self.agent.evaluate(states, actions)
    
    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_value: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        Args:
            rewards: Array of rewards (T,)
            values: Array of state values (T,)
            dones: Array of done flags (T,)
            next_value: Value of next state after trajectory
        
        Returns:
            Tuple of (advantages, returns)
        """
        return self.agent.compute_gae(rewards, values, dones, next_value)
    
    def update(
        self,
        states: Dict[str, torch.Tensor],
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        epochs: int = 4,
        batch_size: int = 64
    ) -> Dict[str, float]:
        """
        Perform PPO update on collected experience.
        
        Args:
            states: Dictionary of batched states
            actions: Actions taken (B, action_dim)
            old_log_probs: Log probabilities from old policy (B,)
            advantages: Advantage estimates (B,)
            returns: Target returns for value function (B,)
            epochs: Number of optimization epochs (default: 4)
            batch_size: Minibatch size (default: 64)
        
        Returns:
            Dictionary of training statistics
        """
        return self.agent.update(states, actions, old_log_probs, advantages, returns, epochs, batch_size)
    
    def save(self, path: str) -> None:
        """
        Save the agent to disk.
        
        Args:
            path: Directory path to save the model
        """
        self.agent.save(path)
    
    def load(self, path: str) -> None:
        """
        Load the agent from disk.
        
        Args:
            path: Directory path to load the model from
        """
        self.agent.load(path)
    
    def get_model(self) -> PPOAgent:
        """
        Get the underlying PPO agent model.
        
        Returns:
            PPOAgent instance
        """
        return self.agent


# =============================================================================
# Helper functions for data collection and training
# =============================================================================

def create_rollout_buffer() -> Dict[str, List]:
    """
    Create a rollout buffer for collecting experience.
    
    Returns:
        Empty rollout buffer dictionary
    """
    return {
        'bev': [],
        'vehicle_state': [],
        'perception_features': [],
        'actions': [],
        'rewards': [],
        'values': [],
        'log_probs': [],
        'dones': []
    }


def add_to_rollout_buffer(
    buffer: Dict[str, List],
    state: Dict[str, np.ndarray],
    action: np.ndarray,
    reward: float,
    value: float,
    log_prob: float,
    done: bool
) -> None:
    """
    Add a transition to the rollout buffer.
    
    Args:
        buffer: Rollout buffer dictionary
        state: State dictionary
        action: Action taken
        reward: Reward received
        value: Value estimate
        log_prob: Log probability of action
        done: Done flag
    """
    buffer['bev'].append(state['bev'])
    buffer['vehicle_state'].append(state['vehicle_state'])
    
    if 'perception_features' in state:
        buffer['perception_features'].append(state['perception_features'])
    
    buffer['actions'].append(action)
    buffer['rewards'].append(reward)
    buffer['values'].append(value)
    buffer['log_probs'].append(log_prob)
    buffer['dones'].append(done)


def prepare_batch(
    buffer: Dict[str, List],
    advantages: np.ndarray,
    returns: np.ndarray,
    device: torch.device
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Prepare rollout buffer data for training.
    
    Args:
        buffer: Rollout buffer with collected experience
        advantages: Computed advantages
        returns: Computed returns
        device: Device to move tensors to
    
    Returns:
        Tuple of (states, actions, old_log_probs, advantages, returns) as tensors
    """
    # Convert to tensors
    bev = torch.from_numpy(np.array(buffer['bev'])).float().to(device)
    vehicle_state = torch.from_numpy(np.array(buffer['vehicle_state'])).float().to(device)
    
    states = {
        'bev': bev,
        'vehicle_state': vehicle_state
    }
    
    if buffer['perception_features']:
        states['perception_features'] = torch.from_numpy(
            np.array(buffer['perception_features'])
        ).float().to(device)
    
    actions = torch.from_numpy(np.array(buffer['actions'])).float().to(device)
    old_log_probs = torch.from_numpy(np.array(buffer['log_probs'])).float().to(device)
    advantages = torch.from_numpy(advantages).float().to(device)
    returns = torch.from_numpy(returns).float().to(device)
    
    return states, actions, old_log_probs, advantages, returns


# =============================================================================
# Example usage and testing
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("SYNAPSCAPE Decision Agent - Test Suite")
    print("=" * 60 + "\n")
    
    # Initialize agent
    agent = Decision(state_dim=10, action_dim=3, lr=3e-4)
    
    # Test single action selection
    print("Testing action selection...")
    test_state = {
        'bev': np.random.randn(3, 256, 256).astype(np.float32),
        'vehicle_state': np.random.randn(10).astype(np.float32),
        'perception_features': np.random.randn(256).astype(np.float32)
    }
    
    action, log_prob, value = agent.select_action(test_state, deterministic=False)
    print(f"Action: steering={action[0]:.3f}, throttle={action[1]:.3f}, brake={action[2]:.3f}")
    print(f"Log prob: {log_prob:.3f}, Value: {value:.3f}")
    
    # Test batch evaluation
    print("\nTesting batch evaluation...")
    batch_states = {
        'bev': torch.randn(32, 3, 256, 256).to(agent.agent.device),
        'vehicle_state': torch.randn(32, 10).to(agent.agent.device),
        'perception_features': torch.randn(32, 256).to(agent.agent.device)
    }
    batch_actions = torch.randn(32, 3).to(agent.agent.device)
    
    log_probs, values, entropy = agent.evaluate(batch_states, batch_actions)
    print(f"Log probs shape: {log_probs.shape}")
    print(f"Values shape: {values.shape}")
    print(f"Entropy shape: {entropy.shape}")
    
    # Test GAE computation
    print("\nTesting GAE computation...")
    rewards = np.random.randn(100).astype(np.float32)
    values = np.random.randn(100).astype(np.float32)
    dones = np.zeros(100, dtype=np.float32)
    dones[50] = 1.0  # Episode boundary
    
    advantages, returns = agent.compute_gae(rewards, values, dones)
    print(f"Advantages shape: {advantages.shape}")
    print(f"Returns shape: {returns.shape}")
    print(f"Advantage mean: {advantages.mean():.3f}, std: {advantages.std():.3f}")
    
    # Test update
    print("\nTesting PPO update...")
    states, actions, old_log_probs, advantages, returns = prepare_batch(
        {
            'bev': [np.random.randn(3, 256, 256).astype(np.float32) for _ in range(64)],
            'vehicle_state': [np.random.randn(10).astype(np.float32) for _ in range(64)],
            'perception_features': [np.random.randn(256).astype(np.float32) for _ in range(64)],
            'actions': [np.random.randn(3).astype(np.float32) for _ in range(64)],
            'rewards': [np.random.randn() for _ in range(64)],
            'values': [np.random.randn() for _ in range(64)],
            'log_probs': [np.random.randn() for _ in range(64)],
            'dones': [0.0 for _ in range(64)]
        },
        np.random.randn(64).astype(np.float32),
        np.random.randn(64).astype(np.float32),
        agent.agent.device
    )
    
    stats = agent.update(states, actions, old_log_probs, advantages, returns, epochs=2, batch_size=16)
    print("Update statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:.6f}")
    
    # Test save/load
    print("\nTesting save/load...")
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        agent.save(tmpdir)
        agent.load(tmpdir)
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
