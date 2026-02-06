"""
SYNAPSCAPE FSD Simulator - Agents Package
==========================================

"Mapping the Neural Road" - Autonomous agent implementations for the SYNAPSCAPE
Full Self-Driving Simulator.

This package contains all 13 autonomous agents that work together to create
a complete self-driving simulation system:

1. WorldBuilder - Scene construction and map management
2. PhysicsEngine - Vehicle dynamics and physics simulation
3. SensorFusion - Multi-sensor data integration
4. Perception - Neural network-based object detection and segmentation
5. Prediction - Trajectory prediction for dynamic objects
6. Decision - High-level driving decisions and planning
7. ADAS - Advanced Driver Assistance Systems
8. SafetyMonitor - Real-time safety monitoring and violation detection
9. RewardShaping - Reinforcement learning reward calculation
10. LearningOrchestrator - PPO training and model management
11. Visualizer - Real-time rendering and visualization
12. InspectorConsole - Debug console and diagnostics
13. (Reserved for future expansion)

Author: SYNAPSCAPE Team
Version: 2.0.0
License: MIT
Python: >=3.11
PyTorch: >=2.0
PyGame: >=2.0
"""

from typing import TYPE_CHECKING

# Import all agent classes from main module for re-export
# These are defined in main.py as stub interfaces for the orchestrator
try:
    from main import (
        AgentInterface,
        WorldBuilderAgent,
        PhysicsEngineAgent,
        SensorFusionAgent,
        PerceptionAgent,
        PredictionAgent,
        DecisionAgent,
        ADASAgent,
        SafetyMonitorAgent,
        RewardShapingAgent,
        LearningOrchestratorAgent,
        VisualizerAgent,
        InspectorConsoleAgent,
    )
    _main_imports_available = True
except ImportError:
    _main_imports_available = False

# =============================================================================
# PACKAGE METADATA
# =============================================================================

__version__ = "2.0.0"
__author__ = "SYNAPSCAPE Team"
__license__ = "MIT"
__all__ = [
    # Agent count
    "AGENT_COUNT",
    "AGENT_NAMES",
    
    # Base interface
    "AgentInterface",
    
    # All 13 agents
    "WorldBuilderAgent",
    "PhysicsEngineAgent",
    "SensorFusionAgent",
    "PerceptionAgent",
    "PredictionAgent",
    "DecisionAgent",
    "ADASAgent",
    "SafetyMonitorAgent",
    "RewardShapingAgent",
    "LearningOrchestratorAgent",
    "VisualizerAgent",
    "InspectorConsoleAgent",
    
    # Initialization order
    "AGENT_INIT_ORDER",
    "AGENT_SHUTDOWN_ORDER",
    
    # Utility functions
    "get_agent_by_name",
    "create_all_agents",
    "validate_agent_dependencies",
]

# =============================================================================
# AGENT REGISTRY
# =============================================================================

AGENT_COUNT: int = 13

AGENT_NAMES: list[str] = [
    "WorldBuilder",
    "PhysicsEngine",
    "SensorFusion",
    "Perception",
    "Prediction",
    "Decision",
    "ADAS",
    "SafetyMonitor",
    "RewardShaping",
    "LearningOrchestrator",
    "Visualizer",
    "InspectorConsole",
    "SystemMonitor",  # Reserved for future expansion
]

# Initialization order (dependencies must be initialized first)
AGENT_INIT_ORDER: list[str] = [
    "WorldBuilder",          # 1. Scene construction (no dependencies)
    "PhysicsEngine",         # 2. Physics simulation (needs world)
    "SensorFusion",          # 3. Sensor integration (needs physics)
    "Perception",            # 4. Neural perception (needs sensors)
    "Prediction",            # 5. Trajectory prediction (needs perception)
    "Decision",              # 6. Decision making (needs prediction)
    "ADAS",                  # 7. ADAS features (needs perception)
    "SafetyMonitor",         # 8. Safety monitoring (needs all above)
    "RewardShaping",         # 9. Reward calculation (needs state)
    "LearningOrchestrator",  # 10. Training (needs rewards)
    "Visualizer",            # 11. Rendering (needs all state)
    "InspectorConsole",      # 12. Debug console (needs all agents)
    "SystemMonitor",         # 13. System monitoring (future)
]

# Shutdown order (reverse of initialization)
AGENT_SHUTDOWN_ORDER: list[str] = list(reversed(AGENT_INIT_ORDER))

# Agent dependencies mapping
AGENT_DEPENDENCIES: dict[str, list[str]] = {
    "WorldBuilder": [],
    "PhysicsEngine": ["WorldBuilder"],
    "SensorFusion": ["PhysicsEngine"],
    "Perception": ["SensorFusion"],
    "Prediction": ["Perception"],
    "Decision": ["Prediction", "Perception"],
    "ADAS": ["Perception", "PhysicsEngine"],
    "SafetyMonitor": ["Perception", "PhysicsEngine", "Decision"],
    "RewardShaping": ["PhysicsEngine", "SafetyMonitor"],
    "LearningOrchestrator": ["RewardShaping", "Decision"],
    "Visualizer": ["Perception", "PhysicsEngine", "WorldBuilder"],
    "InspectorConsole": ["*"],  # Depends on all agents
    "SystemMonitor": ["*"],
}

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_agent_by_name(name: str) -> type:
    """
    Get agent class by name.
    
    Args:
        name: Agent name (e.g., "WorldBuilder", "Perception")
        
    Returns:
        Agent class
        
    Raises:
        ValueError: If agent name is not recognized
    """
    agent_map = {
        "WorldBuilder": WorldBuilderAgent,
        "PhysicsEngine": PhysicsEngineAgent,
        "SensorFusion": SensorFusionAgent,
        "Perception": PerceptionAgent,
        "Prediction": PredictionAgent,
        "Decision": DecisionAgent,
        "ADAS": ADASAgent,
        "SafetyMonitor": SafetyMonitorAgent,
        "RewardShaping": RewardShapingAgent,
        "LearningOrchestrator": LearningOrchestratorAgent,
        "Visualizer": VisualizerAgent,
        "InspectorConsole": InspectorConsoleAgent,
    }
    
    if name not in agent_map:
        raise ValueError(f"Unknown agent: {name}. Available: {list(agent_map.keys())}")
    
    return agent_map[name]


def create_all_agents(config: dict | None = None) -> dict[str, "AgentInterface"]:
    """
    Create all agent instances in the correct initialization order.
    
    Args:
        config: Optional configuration dictionary for agents
        
    Returns:
        Dictionary mapping agent names to agent instances
    """
    config = config or {}
    agents: dict[str, "AgentInterface"] = {}
    
    for name in AGENT_INIT_ORDER:
        if name == "SystemMonitor":
            continue  # Skip future expansion agent
        
        agent_class = get_agent_by_name(name)
        agent_config = config.get(name.lower(), {})
        agents[name] = agent_class(agent_config)
    
    return agents


def validate_agent_dependencies(agents: dict[str, "AgentInterface"]) -> list[str]:
    """
    Validate that all agent dependencies are satisfied.
    
    Args:
        agents: Dictionary of created agents
        
    Returns:
        List of validation errors (empty if valid)
    """
    errors = []
    
    for agent_name, dependencies in AGENT_DEPENDENCIES.items():
        if agent_name not in agents:
            errors.append(f"Missing agent: {agent_name}")
            continue
        
        for dep in dependencies:
            if dep == "*":
                continue  # Wildcard dependency
            if dep not in agents:
                errors.append(f"{agent_name} missing dependency: {dep}")
    
    return errors


# =============================================================================
# AGENT DOCUMENTATION
# =============================================================================

AGENT_DESCRIPTIONS: dict[str, str] = {
    "WorldBuilder": """
        Responsible for scene construction and map management.
        Loads HD maps, constructs road networks, places static objects,
        and manages the simulation environment.
    """,
    "PhysicsEngine": """
        Handles vehicle dynamics and physics simulation.
        Implements realistic vehicle physics including tire models,
        aerodynamics, suspension, and collision detection.
    """,
    "SensorFusion": """
        Integrates data from multiple sensors (cameras, LiDAR, radar, IMU, GPS).
        Provides synchronized, calibrated sensor data to the perception system.
    """,
    "Perception": """
        Neural network-based object detection and scene understanding.
        Uses MobileNetV3 backbone with FPN for detection and segmentation.
        Detects vehicles, pedestrians, cyclists, traffic signs, and lanes.
    """,
    "Prediction": """
        Predicts future trajectories of dynamic objects.
        Uses LSTM and Transformer models to predict motion patterns
        with uncertainty estimation.
    """,
    "Decision": """
        High-level driving decisions and behavior planning.
        Makes strategic decisions like lane changes, speed adjustments,
        and responses to traffic situations.
    """,
    "ADAS": """
        Advanced Driver Assistance Systems.
        Implements TACC (Traffic-Aware Cruise Control), AEB (Automatic
        Emergency Braking), and LKA (Lane Keeping Assist).
    """,
    "SafetyMonitor": """
        Real-time safety monitoring and violation detection.
        Tracks safety metrics, detects traffic violations, and maintains
        a safety score for the driving session.
    """,
    "RewardShaping": """
        Reinforcement learning reward calculation.
        Computes reward signals for PPO training based on driving quality,
        safety, and task completion.
    """,
    "LearningOrchestrator": """
        PPO training and model management.
        Manages the training loop, policy updates, model checkpoints,
        and curriculum learning progression.
    """,
    "Visualizer": """
        Real-time rendering and visualization.
        Renders the 3D environment, sensor overlays, HUD elements,
        and debug visualizations using PyGame.
    """,
    "InspectorConsole": """
        Debug console and diagnostics.
        Provides real-time monitoring of agent states, performance metrics,
        and logging for debugging and development.
    """,
}


def get_agent_description(name: str) -> str:
    """
    Get description for an agent.
    
    Args:
        name: Agent name
        
    Returns:
        Agent description string
    """
    return AGENT_DESCRIPTIONS.get(name, "No description available.")


# =============================================================================
# VERSION CHECK
# =============================================================================

def check_version_compatibility() -> bool:
    """
    Check Python version compatibility.
    
    Returns:
        True if version is compatible
    """
    import sys
    
    version_info = sys.version_info
    if version_info.major < 3 or (version_info.major == 3 and version_info.minor < 11):
        raise RuntimeError(
            f"SYNAPSCAPE requires Python 3.11+, got {version_info.major}.{version_info.minor}"
        )
    
    return True


# Run version check on import
try:
    check_version_compatibility()
except RuntimeError as e:
    import warnings
    warnings.warn(str(e))


# =============================================================================
# RE-EXPORTS (when main.py is available)
# =============================================================================

if _main_imports_available:
    # These are already imported at the top
    pass
else:
    # Define stub classes for standalone usage
    class AgentInterface:
        """Stub AgentInterface for standalone usage."""
        def __init__(self, name: str, config: dict | None = None):
            self.name = name
            self.config = config or {}
            self.enabled = True
            self.initialized = False
    
    class WorldBuilderAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("WorldBuilder", config)
    
    class PhysicsEngineAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("PhysicsEngine", config)
    
    class SensorFusionAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("SensorFusion", config)
    
    class PerceptionAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("Perception", config)
    
    class PredictionAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("Prediction", config)
    
    class DecisionAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("Decision", config)
    
    class ADASAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("ADAS", config)
    
    class SafetyMonitorAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("SafetyMonitor", config)
    
    class RewardShapingAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("RewardShaping", config)
    
    class LearningOrchestratorAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("LearningOrchestrator", config)
    
    class VisualizerAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("Visualizer", config)
    
    class InspectorConsoleAgent(AgentInterface):
        def __init__(self, config: dict | None = None):
            super().__init__("InspectorConsole", config)
