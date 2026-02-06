"""
SYNAPSCAPE LearningOrchestrator Agent
======================================
"Mapping the Neural Road"

Production-grade PPO-based reinforcement learning orchestrator with:
- Prioritized Experience Replay Buffer
- Generalized Advantage Estimation (GAE)
- 6-Stage Curriculum Learning
- TensorBoard Logging & Checkpointing
- Comprehensive Evaluation Framework

Author: SYNAPSCAPE Team
Version: 1.0.0
"""

import os
import time
import pickle
import json
from typing import Dict, List, Tuple, Optional, Callable, Any, NamedTuple
from dataclasses import dataclass, field, asdict
from collections import deque
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.distributions import Categorical, Normal


# =============================================================================
# Type Definitions
# =============================================================================

class Transition(NamedTuple):
    """Single environment transition."""
    state: torch.Tensor
    action: torch.Tensor
    reward: float
    next_state: torch.Tensor
    done: bool
    log_prob: torch.Tensor
    value: torch.Tensor
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CurriculumStage:
    """Configuration for a curriculum learning stage."""
    name: str
    start_episode: int
    end_episode: int
    traffic_density: float
    enable_traffic_lights: bool
    enable_pedestrians: bool
    weather_condition: str
    road_condition: str
    performance_threshold: float
    description: str


@dataclass
class EpisodeStats:
    """Statistics for a single episode."""
    episode: int
    total_reward: float
    length: int
    success: bool
    collisions: int
    lane_violations: int
    speed_violations: int
    traffic_light_violations: int
    pedestrian_violations: int
    avg_speed: float
    completion_percentage: float
    safety_score: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class TrainingConfig:
    """Training hyperparameters and configuration."""
    # Buffer settings
    buffer_size: int = 100_000
    use_prioritized_replay: bool = True
    priority_alpha: float = 0.6
    priority_beta_start: float = 0.4
    priority_beta_frames: int = 100_000
    
    # PPO settings
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    batch_size: int = 64
    num_mini_batches: int = 4
    
    # KL divergence early stopping
    target_kl: float = 0.01
    use_kl_early_stopping: bool = True
    
    # Learning rates
    policy_lr: float = 3e-4
    value_lr: float = 3e-4
    
    # Training schedule
    total_episodes: int = 100_000
    steps_per_rollout: int = 2048
    eval_interval: int = 100
    checkpoint_interval: int = 1000
    
    # Curriculum settings
    curriculum_advance_threshold: float = 0.8
    min_episodes_per_stage: int = 1000
    
    # Device
    device: str = "auto"
    
    # Logging
    log_dir: str = "./runs/synapscape"
    checkpoint_dir: str = "./checkpoints"
    
    def __post_init__(self):
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# Prioritized Replay Buffer
# =============================================================================

class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer for PPO training.
    
    Implements proportional prioritization using a sum tree data structure
    for efficient O(log n) sampling.
    
    Reference: Schaul et al. "Prioritized Experience Replay" (2016)
    """
    
    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100_000,
        device: str = "cpu"
    ):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling correction
            beta_frames: Number of frames to anneal beta to 1.0
            device: Device for tensor storage
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.device = device
        self.frame = 1
        
        # Sum tree for efficient prioritized sampling
        self._tree_capacity = 1
        while self._tree_capacity < capacity:
            self._tree_capacity *= 2
        
        self._sum_tree = np.zeros(2 * self._tree_capacity, dtype=np.float64)
        self._min_tree = np.full(2 * self._tree_capacity, np.inf, dtype=np.float64)
        
        # Storage
        self._states: List[torch.Tensor] = []
        self._actions: List[torch.Tensor] = []
        self._rewards: List[float] = []
        self._next_states: List[torch.Tensor] = []
        self._dones: List[bool] = []
        self._log_probs: List[torch.Tensor] = []
        self._values: List[torch.Tensor] = []
        self._infos: List[Dict] = []
        
        self._position = 0
        self._size = 0
        
        # Maximum priority seen (for new transitions)
        self._max_priority = 1.0
        
    def __len__(self) -> int:
        return self._size
    
    @property
    def beta(self) -> float:
        """Current beta value for importance sampling correction."""
        fraction = min(1.0, self.frame / self.beta_frames)
        return self.beta_start + fraction * (1.0 - self.beta_start)
    
    def _tree_set(self, tree: np.ndarray, idx: int, value: float) -> None:
        """Set value in segment tree and propagate changes."""
        idx += self._tree_capacity
        tree[idx] = value
        
        # Propagate up
        idx //= 2
        while idx >= 1:
            tree[idx] = tree[2 * idx] + tree[2 * idx + 1]
            idx //= 2
    
    def _tree_get(self, tree: np.ndarray, value: float) -> int:
        """Get leaf index for given cumulative value."""
        idx = 1
        while idx < self._tree_capacity:
            if value <= tree[2 * idx]:
                idx = 2 * idx
            else:
                value -= tree[2 * idx]
                idx = 2 * idx + 1
        return idx - self._tree_capacity
    
    def _sum_tree_sum(self) -> float:
        """Get total sum of priorities."""
        return self._sum_tree[1]
    
    def _sum_tree_min(self) -> float:
        """Get minimum priority."""
        return self._min_tree[1]
    
    def push(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: float,
        next_state: torch.Tensor,
        done: bool,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        info: Optional[Dict] = None
    ) -> None:
        """
        Add transition to buffer with maximum priority.
        
        Args:
            state: Current state tensor
            action: Action taken
            reward: Reward received
            next_state: Next state tensor
            done: Whether episode ended
            log_prob: Log probability of action
            value: Estimated state value
            info: Additional info dict
        """
        # Store transition
        if self._size < self.capacity:
            self._states.append(state.cpu())
            self._actions.append(action.cpu())
            self._rewards.append(reward)
            self._next_states.append(next_state.cpu())
            self._dones.append(done)
            self._log_probs.append(log_prob.cpu())
            self._values.append(value.cpu())
            self._infos.append(info or {})
            self._size += 1
        else:
            self._states[self._position] = state.cpu()
            self._actions[self._position] = action.cpu()
            self._rewards[self._position] = reward
            self._next_states[self._position] = next_state.cpu()
            self._dones[self._position] = done
            self._log_probs[self._position] = log_prob.cpu()
            self._values[self._position] = value.cpu()
            self._infos[self._position] = info or {}
        
        # Set priority
        priority = self._max_priority ** self.alpha
        self._tree_set(self._sum_tree, self._position, priority)
        self._tree_set(self._min_tree, self._position, priority)
        
        self._position = (self._position + 1) % self.capacity
    
    def sample(
        self,
        batch_size: int,
        device: Optional[str] = None
    ) -> Tuple[Transition, np.ndarray, np.ndarray]:
        """
        Sample batch of transitions with prioritized sampling.
        
        Args:
            batch_size: Number of transitions to sample
            device: Device to move tensors to
            
        Returns:
            Tuple of (transitions, indices, importance_weights)
        """
        if device is None:
            device = self.device
            
        indices = np.zeros(batch_size, dtype=np.int64)
        priorities = np.zeros(batch_size, dtype=np.float64)
        
        # Sample using sum tree
        segment = self._sum_tree_sum() / batch_size
        
        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            value = np.random.uniform(low, high)
            idx = self._tree_get(self._sum_tree, value)
            
            # Handle edge case
            if idx >= self._size:
                idx = np.random.randint(0, self._size)
            
            indices[i] = idx
            priorities[i] = self._sum_tree[self._tree_capacity + idx]
        
        # Compute importance sampling weights
        min_priority = self._sum_tree_min()
        if min_priority == 0 or self._sum_tree_sum() == 0:
            weights = np.ones(batch_size, dtype=np.float32)
        else:
            min_prob = min_priority / self._sum_tree_sum()
            max_weight = (min_prob * self._size) ** (-self.beta)
            
            probs = priorities / self._sum_tree_sum()
            weights = (probs * self._size) ** (-self.beta)
            weights /= max_weight  # Normalize
        
        # Build batch
        states = torch.stack([self._states[i] for i in indices]).to(device)
        actions = torch.stack([self._actions[i] for i in indices]).to(device)
        rewards = torch.tensor([self._rewards[i] for i in indices], 
                               dtype=torch.float32, device=device)
        next_states = torch.stack([self._next_states[i] for i in indices]).to(device)
        dones = torch.tensor([self._dones[i] for i in indices], 
                            dtype=torch.float32, device=device)
        log_probs = torch.stack([self._log_probs[i] for i in indices]).to(device)
        values = torch.stack([self._values[i] for i in indices]).to(device)
        
        batch = Transition(
            state=states,
            action=actions,
            reward=rewards,
            next_state=next_states,
            done=dones,
            log_prob=log_probs,
            value=values,
            info={}
        )
        
        self.frame += 1
        
        return batch, indices, weights.astype(np.float32)
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """
        Update priorities for sampled transitions.
        
        Args:
            indices: Indices of transitions
            priorities: New priority values (typically TD errors)
        """
        for idx, priority in zip(indices, priorities):
            priority = max(priority, 1e-6)  # Ensure positive
            self._max_priority = max(self._max_priority, priority)
            
            priority_alpha = priority ** self.alpha
            self._tree_set(self._sum_tree, idx, priority_alpha)
            self._tree_set(self._min_tree, idx, priority_alpha)
    
    def get_all(self, device: Optional[str] = None) -> Transition:
        """Get all transitions in buffer."""
        if device is None:
            device = self.device
            
        states = torch.stack(self._states[:self._size]).to(device)
        actions = torch.stack(self._actions[:self._size]).to(device)
        rewards = torch.tensor(self._rewards[:self._size], 
                              dtype=torch.float32, device=device)
        next_states = torch.stack(self._next_states[:self._size]).to(device)
        dones = torch.tensor(self._dones[:self._size], 
                            dtype=torch.float32, device=device)
        log_probs = torch.stack(self._log_probs[:self._size]).to(device)
        values = torch.stack(self._values[:self._size]).to(device)
        
        return Transition(
            state=states,
            action=actions,
            reward=rewards,
            next_state=next_states,
            done=dones,
            log_prob=log_probs,
            value=values,
            info={}
        )
    
    def clear(self) -> None:
        """Clear all transitions from buffer."""
        self._states.clear()
        self._actions.clear()
        self._rewards.clear()
        self._next_states.clear()
        self._dones.clear()
        self._log_probs.clear()
        self._values.clear()
        self._infos.clear()
        
        self._sum_tree.fill(0)
        self._min_tree.fill(np.inf)
        
        self._position = 0
        self._size = 0
        self._max_priority = 1.0
        self.frame = 1


class SimpleReplayBuffer:
    """Simple FIFO replay buffer without prioritization."""
    
    def __init__(self, capacity: int, device: str = "cpu"):
        self.capacity = capacity
        self.device = device
        self.buffer: deque = deque(maxlen=capacity)
        
    def __len__(self) -> int:
        return len(self.buffer)
    
    def push(self, *args, **kwargs) -> None:
        """Add transition to buffer."""
        self.buffer.append(Transition(*args, **kwargs))
    
    def sample(
        self,
        batch_size: int,
        device: Optional[str] = None
    ) -> Tuple[Transition, np.ndarray, np.ndarray]:
        """Sample random batch."""
        if device is None:
            device = self.device
            
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        
        states = torch.stack([t.state for t in batch]).to(device)
        actions = torch.stack([t.action for t in batch]).to(device)
        rewards = torch.tensor([t.reward for t in batch], 
                               dtype=torch.float32, device=device)
        next_states = torch.stack([t.next_state for t in batch]).to(device)
        dones = torch.tensor([t.done for t in batch], 
                            dtype=torch.float32, device=device)
        log_probs = torch.stack([t.log_prob for t in batch]).to(device)
        values = torch.stack([t.value for t in batch]).to(device)
        
        transitions = Transition(
            state=states,
            action=actions,
            reward=rewards,
            next_state=next_states,
            done=dones,
            log_prob=log_probs,
            value=values,
            info={}
        )
        
        weights = np.ones(batch_size, dtype=np.float32)
        
        return transitions, indices, weights
    
    def get_all(self, device: Optional[str] = None) -> Transition:
        """Get all transitions."""
        if device is None:
            device = self.device
            
        states = torch.stack([t.state for t in self.buffer]).to(device)
        actions = torch.stack([t.action for t in self.buffer]).to(device)
        rewards = torch.tensor([t.reward for t in self.buffer], 
                              dtype=torch.float32, device=device)
        next_states = torch.stack([t.next_state for t in self.buffer]).to(device)
        dones = torch.tensor([t.done for t in self.buffer], 
                            dtype=torch.float32, device=device)
        log_probs = torch.stack([t.log_prob for t in self.buffer]).to(device)
        values = torch.stack([t.value for t in self.buffer]).to(device)
        
        return Transition(
            state=states,
            action=actions,
            reward=rewards,
            next_state=next_states,
            done=dones,
            log_prob=log_probs,
            value=values,
            info={}
        )
    
    def clear(self) -> None:
        """Clear buffer."""
        self.buffer.clear()


# =============================================================================
# Curriculum Learning Manager
# =============================================================================

class CurriculumManager:
    """
    Manages 6-stage curriculum learning for autonomous driving.
    
    Stages progressively increase difficulty:
    1. Empty highway, perfect conditions
    2. Light traffic added
    3. Traffic lights added
    4. Pedestrians added
    5. Weather/road conditions added
    6. Full complexity with dense traffic
    """
    
    STAGES = [
        CurriculumStage(
            name="stage_1_empty_highway",
            start_episode=0,
            end_episode=10_000,
            traffic_density=0.0,
            enable_traffic_lights=False,
            enable_pedestrians=False,
            weather_condition="clear",
            road_condition="dry",
            performance_threshold=0.7,
            description="Empty highway, perfect conditions"
        ),
        CurriculumStage(
            name="stage_2_light_traffic",
            start_episode=10_000,
            end_episode=25_000,
            traffic_density=0.2,
            enable_traffic_lights=False,
            enable_pedestrians=False,
            weather_condition="clear",
            road_condition="dry",
            performance_threshold=0.75,
            description="Add light traffic"
        ),
        CurriculumStage(
            name="stage_3_traffic_lights",
            start_episode=25_000,
            end_episode=45_000,
            traffic_density=0.3,
            enable_traffic_lights=True,
            enable_pedestrians=False,
            weather_condition="clear",
            road_condition="dry",
            performance_threshold=0.75,
            description="Add traffic lights"
        ),
        CurriculumStage(
            name="stage_4_pedestrians",
            start_episode=45_000,
            end_episode=70_000,
            traffic_density=0.4,
            enable_traffic_lights=True,
            enable_pedestrians=True,
            weather_condition="clear",
            road_condition="dry",
            performance_threshold=0.8,
            description="Add pedestrians"
        ),
        CurriculumStage(
            name="stage_5_weather",
            start_episode=70_000,
            end_episode=85_000,
            traffic_density=0.5,
            enable_traffic_lights=True,
            enable_pedestrians=True,
            weather_condition="variable",
            road_condition="variable",
            performance_threshold=0.75,
            description="Add weather/road conditions"
        ),
        CurriculumStage(
            name="stage_6_full_complexity",
            start_episode=85_000,
            end_episode=100_000,
            traffic_density=0.7,
            enable_traffic_lights=True,
            enable_pedestrians=True,
            weather_condition="adverse",
            road_condition="adverse",
            performance_threshold=0.8,
            description="Full complexity, dense traffic"
        ),
    ]
    
    def __init__(
        self,
        advance_threshold: float = 0.8,
        min_episodes_per_stage: int = 1000
    ):
        """
        Initialize curriculum manager.
        
        Args:
            advance_threshold: Minimum performance to advance stage
            min_episodes_per_stage: Minimum episodes before advancing
        """
        self.advance_threshold = advance_threshold
        self.min_episodes_per_stage = min_episodes_per_stage
        self.current_stage_idx = 0
        self.stage_start_episode = 0
        self.stage_performance_history: deque = deque(maxlen=100)
        
    @property
    def current_stage(self) -> CurriculumStage:
        """Get current curriculum stage."""
        return self.STAGES[self.current_stage_idx]
    
    @property
    def is_complete(self) -> bool:
        """Check if all stages completed."""
        return self.current_stage_idx >= len(self.STAGES) - 1
    
    def get_env_config(self) -> Dict[str, Any]:
        """Get environment configuration for current stage."""
        stage = self.current_stage
        return {
            "traffic_density": stage.traffic_density,
            "enable_traffic_lights": stage.enable_traffic_lights,
            "enable_pedestrians": stage.enable_pedestrians,
            "weather_condition": stage.weather_condition,
            "road_condition": stage.road_condition,
        }
    
    def update(self, episode: int, avg_reward: float, success_rate: float) -> bool:
        """
        Update curriculum based on performance.
        
        Args:
            episode: Current episode number
            avg_reward: Average reward over recent episodes
            success_rate: Success rate over recent episodes
            
        Returns:
            True if stage advanced
        """
        if self.is_complete:
            return False
            
        # Track performance
        self.stage_performance_history.append({
            "episode": episode,
            "reward": avg_reward,
            "success_rate": success_rate
        })
        
        # Check if ready to advance
        episodes_in_stage = episode - self.stage_start_episode
        if episodes_in_stage < self.min_episodes_per_stage:
            return False
        
        # Calculate average performance
        if len(self.stage_performance_history) < 50:
            return False
            
        recent_success = np.mean([
            p["success_rate"] for p in self.stage_performance_history
        ])
        
        stage = self.current_stage
        threshold = max(self.advance_threshold, stage.performance_threshold)
        
        if recent_success >= threshold:
            self._advance_stage(episode)
            return True
        
        return False
    
    def _advance_stage(self, episode: int) -> None:
        """Advance to next curriculum stage."""
        old_stage = self.current_stage
        self.current_stage_idx += 1
        self.stage_start_episode = episode
        self.stage_performance_history.clear()
        
        new_stage = self.current_stage
        print(f"\n{'='*60}")
        print(f"CURRICULUM ADVANCE: Episode {episode}")
        print(f"  From: {old_stage.name} - {old_stage.description}")
        print(f"  To:   {new_stage.name} - {new_stage.description}")
        print(f"{'='*60}\n")
    
    def force_stage(self, stage_idx: int, episode: int) -> None:
        """Force set curriculum stage (for loading checkpoints)."""
        if 0 <= stage_idx < len(self.STAGES):
            self.current_stage_idx = stage_idx
            self.stage_start_episode = episode
            self.stage_performance_history.clear()
    
    def get_state(self) -> Dict[str, Any]:
        """Get serializable state."""
        return {
            "current_stage_idx": self.current_stage_idx,
            "stage_start_episode": self.stage_start_episode,
            "stage_performance_history": list(self.stage_performance_history),
        }
    
    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore from serialized state."""
        self.current_stage_idx = state["current_stage_idx"]
        self.stage_start_episode = state["stage_start_episode"]
        self.stage_performance_history = deque(
            state.get("stage_performance_history", []),
            maxlen=100
        )


# =============================================================================
# Learning Orchestrator
# =============================================================================

class LearningOrchestrator:
    """
    SYNAPSCAPE LearningOrchestrator - "Mapping the Neural Road"
    
    Orchestrates PPO-based reinforcement learning with:
    - Prioritized experience replay
    - Generalized Advantage Estimation (GAE)
    - 6-stage curriculum learning
    - Comprehensive logging and checkpointing
    
    This is the central training coordinator for the SYNAPSCAPE
    autonomous driving system.
    """
    
    def __init__(
        self,
        decision_agent: nn.Module,
        config: Optional[TrainingConfig] = None,
        optimizer: Optional[optim.Optimizer] = None
    ):
        """
        Initialize LearningOrchestrator.
        
        Args:
            decision_agent: The policy network (DecisionAgent)
            config: Training configuration
            optimizer: Optional custom optimizer
        """
        self.config = config or TrainingConfig()
        self.device = torch.device(self.config.device)
        
        # Decision agent (policy network)
        self.decision_agent = decision_agent.to(self.device)
        
        # Optimizer
        if optimizer is None:
            self.optimizer = optim.Adam(
                self.decision_agent.parameters(),
                lr=self.config.policy_lr
            )
        else:
            self.optimizer = optimizer
        
        # Replay buffer
        if self.config.use_prioritized_replay:
            self.buffer = PrioritizedReplayBuffer(
                capacity=self.config.buffer_size,
                alpha=self.config.priority_alpha,
                beta_start=self.config.priority_beta_start,
                beta_frames=self.config.priority_beta_frames,
                device=self.config.device
            )
        else:
            self.buffer = SimpleReplayBuffer(
                capacity=self.config.buffer_size,
                device=self.config.device
            )
        
        # Curriculum manager
        self.curriculum = CurriculumManager(
            advance_threshold=self.config.curriculum_advance_threshold,
            min_episodes_per_stage=self.config.min_episodes_per_stage
        )
        
        # Training state
        self.episode = 0
        self.total_steps = 0
        self.best_reward = -float('inf')
        self.best_safety_score = 0.0
        
        # Statistics tracking
        self.episode_stats: List[EpisodeStats] = []
        self.recent_rewards: deque = deque(maxlen=100)
        self.recent_lengths: deque = deque(maxlen=100)
        self.recent_successes: deque = deque(maxlen=100)
        self.recent_safety_scores: deque = deque(maxlen=100)
        
        # Evaluation tracking
        self.eval_results: List[Dict] = []
        
        # TensorBoard writer
        self.writer: Optional[SummaryWriter] = None
        
        # Create directories
        os.makedirs(self.config.log_dir, exist_ok=True)
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        
        print(f"SYNAPSCAPE LearningOrchestrator initialized")
        print(f"  Device: {self.device}")
        print(f"  Buffer: {type(self.buffer).__name__}")
        print(f"  Curriculum: {len(self.curriculum.STAGES)} stages")
        print(f"  Current Stage: {self.curriculum.current_stage.name}")
    
    # =====================================================================
    # Rollout Collection
    # =====================================================================
    
    def collect_rollout(
        self,
        env: Any,
        num_steps: int,
        deterministic: bool = False
    ) -> List[EpisodeStats]:
        """
        Collect rollout from environment.
        
        Args:
            env: Environment to interact with
            num_steps: Number of steps to collect
            deterministic: Use deterministic policy
            
        Returns:
            List of episode statistics
        """
        state = env.reset()
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32)
        state = state.to(self.device)
        
        episode_stats = []
        episode_reward = 0.0
        episode_length = 0
        episode_collisions = 0
        episode_violations = {
            "lane": 0,
            "speed": 0,
            "traffic_light": 0,
            "pedestrian": 0
        }
        speeds = []
        
        for step in range(num_steps):
            # Get action from policy
            with torch.no_grad():
                action, log_prob, value = self._select_action(state, deterministic)
            
            # Step environment
            next_state, reward, done, info = env.step(action.cpu().numpy())
            
            if not isinstance(next_state, torch.Tensor):
                next_state = torch.tensor(next_state, dtype=torch.float32)
            next_state = next_state.to(self.device)
            
            # Track statistics
            episode_reward += reward
            episode_length += 1
            
            if info.get("collision", False):
                episode_collisions += 1
            if info.get("lane_violation", False):
                episode_violations["lane"] += 1
            if info.get("speed_violation", False):
                episode_violations["speed"] += 1
            if info.get("traffic_light_violation", False):
                episode_violations["traffic_light"] += 1
            if info.get("pedestrian_violation", False):
                episode_violations["pedestrian"] += 1
            
            if "speed" in info:
                speeds.append(info["speed"])
            
            # Store transition
            self.buffer.push(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
                log_prob=log_prob,
                value=value,
                info=info
            )
            
            self.total_steps += 1
            
            if done:
                # Record episode stats
                stats = EpisodeStats(
                    episode=self.episode,
                    total_reward=episode_reward,
                    length=episode_length,
                    success=info.get("success", False),
                    collisions=episode_collisions,
                    lane_violations=episode_violations["lane"],
                    speed_violations=episode_violations["speed"],
                    traffic_light_violations=episode_violations["traffic_light"],
                    pedestrian_violations=episode_violations["pedestrian"],
                    avg_speed=np.mean(speeds) if speeds else 0.0,
                    completion_percentage=info.get("completion", 0.0),
                    safety_score=self._compute_safety_score(
                        episode_collisions, episode_violations, episode_length
                    )
                )
                episode_stats.append(stats)
                
                # Reset for next episode
                state = env.reset()
                if not isinstance(state, torch.Tensor):
                    state = torch.tensor(state, dtype=torch.float32)
                state = state.to(self.device)
                
                episode_reward = 0.0
                episode_length = 0
                episode_collisions = 0
                episode_violations = {k: 0 for k in episode_violations}
                speeds = []
            else:
                state = next_state
        
        return episode_stats
    
    def _select_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select action from policy.
        
        Args:
            state: Current state
            deterministic: Use deterministic policy
            
        Returns:
            Tuple of (action, log_prob, value)
        """
        # Add batch dimension if needed
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        # Forward pass through decision agent
        output = self.decision_agent(state)
        
        # Extract action distribution and value
        if isinstance(output, dict):
            action_logits = output.get("action_logits")
            value = output.get("value")
        elif isinstance(output, tuple):
            action_logits, value = output
        else:
            # Assume output is action logits
            action_logits = output
            value = torch.zeros(1, device=self.device)
        
        # Create distribution
        if action_logits.dim() > 1 and action_logits.shape[-1] > 1:
            dist = Categorical(logits=action_logits)
        else:
            # Continuous action space
            dist = Normal(action_logits, torch.ones_like(action_logits) * 0.1)
        
        # Sample or take mode
        if deterministic:
            if isinstance(dist, Categorical):
                action = torch.argmax(action_logits, dim=-1)
            else:
                action = action_logits
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action.squeeze(), log_prob.squeeze(), value.squeeze()
    
    def _compute_safety_score(
        self,
        collisions: int,
        violations: Dict[str, int],
        episode_length: int
    ) -> float:
        """Compute safety score for episode."""
        if episode_length == 0:
            return 0.0
        
        total_violations = sum(violations.values())
        violation_rate = total_violations / episode_length
        collision_penalty = min(collisions * 0.2, 1.0)
        
        score = 1.0 - violation_rate - collision_penalty
        return max(0.0, min(1.0, score))
    
    # =====================================================================
    # GAE Computation
    # =====================================================================
    
    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        GAE provides a bias-variance tradeoff for advantage estimation:
        A_t = sum_{l=0}^inf (gamma * lambda)^l * delta_{t+l}
        
        where delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
        
        Reference: Schulman et al. "High-Dimensional Continuous Control Using
        Generalized Advantage Estimation" (2016)
        
        Args:
            rewards: Reward tensor [T]
            values: Value estimates [T]
            dones: Done flags [T]
            next_value: Value of next state (for bootstrap)
            
        Returns:
            Tuple of (advantages, returns)
        """
        T = len(rewards)
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)
        
        gamma = self.config.gamma
        lam = self.config.gae_lambda
        
        # Bootstrap with next value
        if next_value is None:
            next_value = torch.tensor(0.0, device=rewards.device)
        
        gae = 0.0
        next_val = next_value
        
        for t in reversed(range(T)):
            if t == T - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            # TD error
            delta = rewards[t] + gamma * next_val * (1 - dones[t]) - values[t]
            
            # GAE
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            advantages[t] = gae
            
            # Return = advantage + value
            returns[t] = advantages[t] + values[t]
        
        return advantages, returns
    
    # =====================================================================
    # PPO Training
    # =====================================================================
    
    def train_step(self) -> Dict[str, float]:
        """
        Perform PPO training update.
        
        Returns:
            Dictionary of training metrics
        """
        if len(self.buffer) < self.config.batch_size:
            return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
        
        # Get all transitions
        transitions = self.buffer.get_all(self.device)
        
        # Compute advantages
        advantages, returns = self.compute_gae(
            transitions.reward,
            transitions.value,
            transitions.done
        )
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Store old log probs
        old_log_probs = transitions.log_prob.detach()
        
        # Training metrics
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        num_updates = 0
        kl_exceeded = False
        
        # PPO epochs
        for epoch in range(self.config.ppo_epochs):
            if kl_exceeded:
                break
            
            # Generate random indices
            indices = torch.randperm(len(transitions.state))
            
            # Mini-batch updates
            batch_size = len(indices) // self.config.num_mini_batches
            
            for start in range(0, len(indices), batch_size):
                end = min(start + batch_size, len(indices))
                mb_indices = indices[start:end]
                
                # Get mini-batch
                mb_states = transitions.state[mb_indices]
                mb_actions = transitions.action[mb_indices]
                mb_advantages = advantages[mb_indices]
                mb_returns = returns[mb_indices]
                mb_old_log_probs = old_log_probs[mb_indices]
                mb_old_values = transitions.value[mb_indices]
                
                # Forward pass
                output = self.decision_agent(mb_states)
                
                if isinstance(output, dict):
                    action_logits = output.get("action_logits")
                    values = output.get("value")
                elif isinstance(output, tuple):
                    action_logits, values = output
                else:
                    action_logits = output
                    values = mb_old_values
                
                # Compute log probs
                if action_logits.dim() > 1 and action_logits.shape[-1] > 1:
                    dist = Categorical(logits=action_logits)
                else:
                    dist = Normal(action_logits, torch.ones_like(action_logits) * 0.1)
                
                log_probs = dist.log_prob(mb_actions).sum(dim=-1)
                entropy = dist.entropy().mean()
                
                # Policy loss (PPO clip)
                ratio = torch.exp(log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config.clip_epsilon,
                    1 + self.config.clip_epsilon
                ) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                if values is not None:
                    value_pred_clipped = mb_old_values + torch.clamp(
                        values - mb_old_values,
                        -self.config.clip_epsilon,
                        self.config.clip_epsilon
                    )
                    value_loss1 = (values - mb_returns) ** 2
                    value_loss2 = (value_pred_clipped - mb_returns) ** 2
                    value_loss = 0.5 * torch.max(value_loss1, value_loss2).mean()
                else:
                    value_loss = torch.tensor(0.0, device=self.device)
                
                # Total loss
                loss = (
                    policy_loss +
                    self.config.value_loss_coef * value_loss -
                    self.config.entropy_coef * entropy
                )
                
                # KL divergence check
                with torch.no_grad():
                    log_ratio = log_probs - mb_old_log_probs
                    kl = (torch.exp(log_ratio) - 1 - log_ratio).mean()
                    total_kl = kl.item()
                    
                    if self.config.use_kl_early_stopping and kl > self.config.target_kl:
                        kl_exceeded = True
                        break
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.decision_agent.parameters(),
                    self.config.max_grad_norm
                )
                self.optimizer.step()
                
                # Track metrics
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                num_updates += 1
        
        # Average metrics
        if num_updates > 0:
            metrics = {
                "loss": total_loss / num_updates,
                "policy_loss": total_policy_loss / num_updates,
                "value_loss": total_value_loss / num_updates,
                "entropy": total_entropy / num_updates,
                "kl_divergence": total_kl,
                "ppo_epochs_completed": epoch + 1,
            }
        else:
            metrics = {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "kl_divergence": total_kl,
                "ppo_epochs_completed": 0,
            }
        
        # Update priorities if using PER
        if isinstance(self.buffer, PrioritizedReplayBuffer):
            with torch.no_grad():
                td_errors = torch.abs(returns - transitions.value)
                self.buffer.update_priorities(
                    np.arange(len(td_errors)),
                    td_errors.cpu().numpy()
                )
        
        # Clear buffer after update
        self.buffer.clear()
        
        return metrics
    
    # =====================================================================
    # Curriculum Management
    # =====================================================================
    
    def update_curriculum(self, episode: int, avg_reward: float) -> bool:
        """
        Update curriculum based on performance.
        
        Args:
            episode: Current episode number
            avg_reward: Average reward over recent episodes
            
        Returns:
            True if curriculum stage advanced
        """
        success_rate = np.mean(self.recent_successes) if self.recent_successes else 0.0
        return self.curriculum.update(episode, avg_reward, success_rate)
    
    # =====================================================================
    # Evaluation
    # =====================================================================
    
    def evaluate(
        self,
        env: Any,
        num_episodes: int = 10,
        deterministic: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate policy.
        
        Args:
            env: Environment to evaluate in
            num_episodes: Number of evaluation episodes
            deterministic: Use deterministic policy
            
        Returns:
            Dictionary of evaluation metrics
        """
        eval_rewards = []
        eval_lengths = []
        eval_successes = []
        eval_collisions = []
        eval_safety_scores = []
        
        for _ in range(num_episodes):
            state = env.reset()
            if not isinstance(state, torch.Tensor):
                state = torch.tensor(state, dtype=torch.float32)
            state = state.to(self.device)
            
            episode_reward = 0.0
            episode_length = 0
            episode_collisions = 0
            episode_violations = {"lane": 0, "speed": 0, "traffic_light": 0, "pedestrian": 0}
            
            done = False
            while not done:
                with torch.no_grad():
                    action, _, _ = self._select_action(state, deterministic)
                
                next_state, reward, done, info = env.step(action.cpu().numpy())
                
                episode_reward += reward
                episode_length += 1
                
                if info.get("collision", False):
                    episode_collisions += 1
                if info.get("lane_violation", False):
                    episode_violations["lane"] += 1
                if info.get("speed_violation", False):
                    episode_violations["speed"] += 1
                if info.get("traffic_light_violation", False):
                    episode_violations["traffic_light"] += 1
                if info.get("pedestrian_violation", False):
                    episode_violations["pedestrian"] += 1
                
                if not isinstance(next_state, torch.Tensor):
                    next_state = torch.tensor(next_state, dtype=torch.float32)
                state = next_state.to(self.device)
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)
            eval_successes.append(info.get("success", False))
            eval_collisions.append(episode_collisions)
            
            safety_score = self._compute_safety_score(
                episode_collisions, episode_violations, episode_length
            )
            eval_safety_scores.append(safety_score)
        
        results = {
            "eval_mean_reward": np.mean(eval_rewards),
            "eval_std_reward": np.std(eval_rewards),
            "eval_mean_length": np.mean(eval_lengths),
            "eval_success_rate": np.mean(eval_successes),
            "eval_mean_collisions": np.mean(eval_collisions),
            "eval_safety_score": np.mean(eval_safety_scores),
        }
        
        self.eval_results.append({
            "episode": self.episode,
            **results
        })
        
        return results
    
    # =====================================================================
    # Logging
    # =====================================================================
    
    def log_statistics(
        self,
        writer: Optional[SummaryWriter] = None,
        episode_stats: Optional[List[EpisodeStats]] = None,
        training_metrics: Optional[Dict[str, float]] = None
    ) -> None:
        """
        Log statistics to TensorBoard.
        
        Args:
            writer: TensorBoard writer (uses self.writer if None)
            episode_stats: Episode statistics to log
            training_metrics: Training metrics to log
        """
        if writer is None:
            writer = self.writer
        
        if writer is None:
            return
        
        # Log episode statistics
        if episode_stats:
            for stat in episode_stats:
                writer.add_scalar("episode/reward", stat.total_reward, stat.episode)
                writer.add_scalar("episode/length", stat.length, stat.episode)
                writer.add_scalar("episode/safety_score", stat.safety_score, stat.episode)
                writer.add_scalar("episode/completion", stat.completion_percentage, stat.episode)
                writer.add_scalar("episode/avg_speed", stat.avg_speed, stat.episode)
                
                writer.add_scalar("violations/collisions", stat.collisions, stat.episode)
                writer.add_scalar("violations/lane", stat.lane_violations, stat.episode)
                writer.add_scalar("violations/speed", stat.speed_violations, stat.episode)
                writer.add_scalar("violations/traffic_light", stat.traffic_light_violations, stat.episode)
                writer.add_scalar("violations/pedestrian", stat.pedestrian_violations, stat.episode)
        
        # Log training metrics
        if training_metrics:
            for key, value in training_metrics.items():
                writer.add_scalar(f"train/{key}", value, self.episode)
        
        # Log running averages
        if self.recent_rewards:
            writer.add_scalar("running/mean_reward", np.mean(self.recent_rewards), self.episode)
        if self.recent_successes:
            writer.add_scalar("running/success_rate", np.mean(self.recent_successes), self.episode)
        if self.recent_safety_scores:
            writer.add_scalar("running/safety_score", np.mean(self.recent_safety_scores), self.episode)
        
        # Log curriculum stage
        writer.add_scalar("curriculum/stage", self.curriculum.current_stage_idx, self.episode)
        
        # Log buffer stats
        writer.add_scalar("buffer/size", len(self.buffer), self.episode)
        
        writer.flush()
    
    def open_writer(self, log_dir: Optional[str] = None) -> SummaryWriter:
        """Open TensorBoard writer."""
        if log_dir is None:
            log_dir = self.config.log_dir
        
        self.writer = SummaryWriter(log_dir)
        return self.writer
    
    def close_writer(self) -> None:
        """Close TensorBoard writer."""
        if self.writer:
            self.writer.close()
            self.writer = None
    
    # =====================================================================
    # Checkpointing
    # =====================================================================
    
    def save_checkpoint(
        self,
        path: Optional[str] = None,
        is_best: bool = False
    ) -> str:
        """
        Save training checkpoint.
        
        Args:
            path: Save path (uses default if None)
            is_best: Whether this is the best model
            
        Returns:
            Path to saved checkpoint
        """
        if path is None:
            filename = f"checkpoint_ep{self.episode}.pt"
            if is_best:
                filename = "best_model.pt"
            path = os.path.join(self.config.checkpoint_dir, filename)
        
        checkpoint = {
            "episode": self.episode,
            "total_steps": self.total_steps,
            "best_reward": self.best_reward,
            "best_safety_score": self.best_safety_score,
            "model_state_dict": self.decision_agent.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "curriculum_state": self.curriculum.get_state(),
            "config": asdict(self.config),
        }
        
        torch.save(checkpoint, path)
        
        # Save metadata
        meta_path = path.replace(".pt", "_meta.json")
        metadata = {
            "episode": self.episode,
            "total_steps": self.total_steps,
            "curriculum_stage": self.curriculum.current_stage_idx,
            "curriculum_stage_name": self.curriculum.current_stage.name,
            "timestamp": time.time(),
        }
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        return path
    
    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """
        Load training checkpoint.
        
        Args:
            path: Path to checkpoint file
            
        Returns:
            Loaded checkpoint dictionary
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.episode = checkpoint["episode"]
        self.total_steps = checkpoint["total_steps"]
        self.best_reward = checkpoint.get("best_reward", -float('inf'))
        self.best_safety_score = checkpoint.get("best_safety_score", 0.0)
        
        self.decision_agent.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if "curriculum_state" in checkpoint:
            self.curriculum.set_state(checkpoint["curriculum_state"])
        
        return checkpoint
    
    # =====================================================================
    # Main Training Loop
    # =====================================================================
    
    def train(
        self,
        env: Any,
        num_episodes: Optional[int] = None,
        callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """
        Main training loop.
        
        Args:
            env: Training environment
            num_episodes: Number of episodes to train (uses config if None)
            callback: Optional callback function(episode, stats, metrics)
            
        Returns:
            Training history dictionary
        """
        if num_episodes is None:
            num_episodes = self.config.total_episodes
        
        # Open TensorBoard writer
        self.open_writer()
        
        print(f"\n{'='*60}")
        print(f"SYNAPSCAPE Training Started")
        print(f"  Episodes: {num_episodes}")
        print(f"  Device: {self.device}")
        print(f"  Curriculum Stage: {self.curriculum.current_stage.name}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        while self.episode < num_episodes:
            # Collect rollout
            rollout_stats = self.collect_rollout(
                env,
                num_steps=self.config.steps_per_rollout
            )
            
            # Update episode counter
            if rollout_stats:
                self.episode = max(s.episode for s in rollout_stats)
            
            # Track statistics
            for stat in rollout_stats:
                self.episode_stats.append(stat)
                self.recent_rewards.append(stat.total_reward)
                self.recent_lengths.append(stat.length)
                self.recent_successes.append(stat.success)
                self.recent_safety_scores.append(stat.safety_score)
            
            # Training update
            training_metrics = self.train_step()
            
            # Log statistics
            self.log_statistics(
                episode_stats=rollout_stats,
                training_metrics=training_metrics
            )
            
            # Update curriculum
            if self.recent_rewards:
                avg_reward = np.mean(self.recent_rewards)
                self.update_curriculum(self.episode, avg_reward)
            
            # Periodic evaluation
            if self.episode % self.config.eval_interval == 0:
                eval_results = self.evaluate(env)
                for key, value in eval_results.items():
                    self.writer.add_scalar(f"eval/{key}", value, self.episode)
                
                # Save best model
                if eval_results["eval_mean_reward"] > self.best_reward:
                    self.best_reward = eval_results["eval_mean_reward"]
                    self.save_checkpoint(is_best=True)
                
                if eval_results["eval_safety_score"] > self.best_safety_score:
                    self.best_safety_score = eval_results["eval_safety_score"]
            
            # Periodic checkpointing
            if self.episode % self.config.checkpoint_interval == 0:
                self.save_checkpoint()
                
                # Print progress
                elapsed = time.time() - start_time
                eps_per_sec = self.episode / elapsed if elapsed > 0 else 0
                
                print(f"Episode {self.episode}/{num_episodes} | "
                      f"Stage: {self.curriculum.current_stage_idx} | "
                      f"Reward: {np.mean(self.recent_rewards):.2f} | "
                      f"Success: {np.mean(self.recent_successes):.2%} | "
                      f"Safety: {np.mean(self.recent_safety_scores):.2f} | "
                      f"EPS: {eps_per_sec:.2f}")
            
            # Callback
            if callback:
                callback(self.episode, rollout_stats, training_metrics)
        
        # Final checkpoint
        self.save_checkpoint()
        
        # Close writer
        self.close_writer()
        
        elapsed = time.time() - start_time
        
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"  Total Episodes: {self.episode}")
        print(f"  Total Steps: {self.total_steps}")
        print(f"  Best Reward: {self.best_reward:.2f}")
        print(f"  Time: {elapsed/3600:.2f} hours")
        print(f"{'='*60}\n")
        
        return {
            "episodes": self.episode,
            "total_steps": self.total_steps,
            "best_reward": self.best_reward,
            "best_safety_score": self.best_safety_score,
            "episode_stats": [asdict(s) for s in self.episode_stats],
            "eval_results": self.eval_results,
            "training_time": elapsed,
        }


# =============================================================================
# Utility Functions
# =============================================================================

def create_default_orchestrator(
    decision_agent: nn.Module,
    log_dir: str = "./runs/synapscape",
    checkpoint_dir: str = "./checkpoints",
    device: str = "auto"
) -> LearningOrchestrator:
    """
    Create LearningOrchestrator with default configuration.
    
    Args:
        decision_agent: Policy network
        log_dir: TensorBoard log directory
        checkpoint_dir: Checkpoint save directory
        device: Computation device
        
    Returns:
        Configured LearningOrchestrator
    """
    config = TrainingConfig(
        log_dir=log_dir,
        checkpoint_dir=checkpoint_dir,
        device=device
    )
    
    return LearningOrchestrator(decision_agent, config)


# =============================================================================
# Main Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    print("SYNAPSCAPE LearningOrchestrator")
    print("=" * 60)
    print("\"Mapping the Neural Road\"")
    print("=" * 60)
    
    # Create dummy policy for demonstration
    class DummyPolicy(nn.Module):
        def __init__(self, state_dim=64, action_dim=4):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(state_dim, 128),
                nn.ReLU(),
                nn.Linear(128, action_dim + 1)  # actions + value
            )
        
        def forward(self, x):
            out = self.fc(x)
            return out[..., :-1], out[..., -1]  # logits, value
    
    # Create orchestrator
    policy = DummyPolicy()
    orchestrator = create_default_orchestrator(policy)
    
    print(f"\nOrchestrator created successfully!")
    print(f"  Buffer type: {type(orchestrator.buffer).__name__}")
    print(f"  Curriculum stages: {len(orchestrator.curriculum.STAGES)}")
    print(f"  Current stage: {orchestrator.curriculum.current_stage.name}")
    
    # Show curriculum stages
    print("\nCurriculum Stages:")
    for i, stage in enumerate(orchestrator.curriculum.STAGES):
        marker = " ->" if i == orchestrator.curriculum.current_stage_idx else "   "
        print(f"{marker} Stage {i}: {stage.name}")
        print(f"      {stage.description}")
        print(f"      Episodes: {stage.start_episode:,} - {stage.end_episode:,}")
