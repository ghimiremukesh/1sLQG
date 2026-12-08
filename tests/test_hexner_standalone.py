import torch

from one_slqg.config.hexner_config import make_hexner_game_config
from one_slqg.games.hexner_game import HexnerGame


def test_hexner_is_double_integrator_and_two_type():
    cfg = make_hexner_game_config(device="cpu")
    cfg.device_resolved = torch.device("cpu")
    cfg.dtype = torch.float32
    game = HexnerGame(cfg)
    assert game.A.shape == (8, 8)
    assert game.B1.shape == (8, 2)
    assert game.B2.shape == (8, 2)
    assert game.I == 2
    assert torch.allclose(game.A[0, 2], torch.tensor(cfg.tau))
    assert torch.allclose(game.B1[0, 0], torch.tensor(0.5 * cfg.tau**2))
