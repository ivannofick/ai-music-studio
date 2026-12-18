"""Multi-Engine Plugin Registry & Process Supervisor for AI Music Studio."""
from .base import EngineAdapter, EngineRegistry, EngineSupervisor, kill_process_group

__all__ = [
    "EngineAdapter",
    "EngineRegistry",
    "EngineSupervisor",
    "kill_process_group",
]
