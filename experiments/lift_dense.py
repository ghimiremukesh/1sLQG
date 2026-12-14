"""Independent joint open-loop Gauss-Newton audit of native tree derivatives."""

import sys
from pathlib import Path

import numpy as np
import torch

from .lift_correct import metrics
from .lift_trial_ilqr import model, setup


def audit(data, device):
    task, t, *_ = setup(Path("runs/ilqr"))
    a, A, B, X = [data[k] for k in ("a", "A", "B", "X")]
    fn, scale = model(t, task, a, A, B, X)
    summary = metrics(t, task, **data)
    step = t.backward(a, fn, summary["damping"], scale)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float64, device=device)

    idx = torch.as_tensor(t.idx, device=device)
    L, K = idx.shape
    leaf = idx[:, -1]
    J = tensor(np.zeros((L, 6, t.n, 8)))
    rows = torch.arange(L, device=device)
    F = tensor(np.eye(A.shape[1])[-6:]).expand(L, -1, -1)
    At, Bt = tensor(A), tensor(B)
    for k in reversed(range(K)):
        ids = idx[:, k]
        J[rows, :, ids, :] = F @ Bt[ids]
        F = F @ At[ids]
    Q = tensor(task.Q[0, :6, :6])
    reach = tensor(t.reach)
    p = tensor(t.post)[leaf]
    z = tensor(X)[leaf, -6:] @ Q + p @ tensor(task.q[:, :6])
    sign = tensor([1] * 4 + [-1] * 4)
    h = reach[:, None] * tensor(scale)
    g = (
        torch.einsum("lcen,lc,l->en", J, z, reach[leaf]) / reach[:, None]
        + tensor(a) * tensor(scale) * sign
    )
    torch.testing.assert_close(g, tensor(step.gradient), atol=1e-10, rtol=1e-9)
    # Congruence transform by the absolute effort diagonal.
    J = J * reach[leaf].sqrt()[:, None, None, None] / h.sqrt()
    R = J.permute(0, 1, 3, 2).reshape(L, 6, -1)
    H = R.flatten(0, 1).T @ (Q @ R).flatten(0, 1)
    H.diagonal().add_(sign.repeat_interleave(t.n))
    n = 4 * t.n
    eig = torch.linalg.eigvalsh(torch.stack([H[:n, :n], -H[n:, n:]]))
    return dict(
        device=str(device),
        margins=eig[:, 0].cpu().tolist(),
        nonpositive=(eig <= 0).sum(1).cpu().tolist(),
        **summary,
    )


if __name__ == "__main__":
    with np.load(Path("runs/ilqr") / sys.argv[1]) as data:
        print(audit(dict(data), "cuda" if torch.cuda.is_available() else "cpu"))
