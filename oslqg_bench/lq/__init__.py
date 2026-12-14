"""Tree Riccati solvers for LQ games with one-sided payoff information.

Use primal_response.fixed_tree for a checked dense primal solve and
primal_response.best_response to score an encoded policy in simultaneous play.
"""

from .config.base_config import GameConfig, TrainingConfig, PathsConfig
from .config.hexner_config import (
    make_hexner_game_config,
    make_hexner_training_config,
    make_hexner_paths_config,
)

__all__ = [
    "GameConfig",
    "TrainingConfig",
    "PathsConfig",
    "make_hexner_game_config",
    "make_hexner_training_config",
    "make_hexner_paths_config",
]

__version__ = "0.2.0"
