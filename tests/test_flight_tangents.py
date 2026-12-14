import shutil

import numpy as np
import pytest
import torch

from experiments.flight_tangents import Tangents, reference

pytest.importorskip("casadi")


@pytest.mark.parametrize(
    "cuda",
    [False] + ([True] if torch.cuda.is_available() and shutil.which("nvcc") else []),
)
def test_bulk_move_columns(cuda):
    model = Tangents(cuda)
    x = np.random.default_rng(292).uniform(-0.7, 0.7, (64, 15))
    x[0] = 0
    x[1, 12:] = [1.0, -1.0, 0.0]
    x[2, 3:6] = 0.0
    x[2, 12:] = [-1.0, 1.0, 0.0]
    t = torch.from_numpy(x)
    data = t.cuda() if cuda else t
    result = model(data).cpu().numpy()
    np.testing.assert_allclose(result, reference(t), atol=1e-9, rtol=1e-9)
    for bad in [data[:0], data.float(), data[:, 1:], data.clone().requires_grad_()]:
        with pytest.raises(ValueError):
            model(bad)
