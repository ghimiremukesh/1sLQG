"""Alternating PPO with type-aware P1 and public-history P2 policies."""

import math
import numpy as np
import torch
from torch import nn
from .planners import update_belief


class ActorCritic(nn.Module):
    def __init__(self, nx, nu, role, width, recurrent, legacy_p2=False):
        super().__init__()
        self.role = role
        self.width = width
        self.recurrent = recurrent
        self.legacy_p2 = role == 2 and legacy_p2
        # Preserve the shape of archived P2 weights when loading an old P1.
        inputs = nx + 2 * nu + 1 + 2 + (nu if self.legacy_p2 else 0)
        self.encoder = nn.Sequential(nn.Linear(inputs, width), nn.Tanh())
        self.memory = nn.GRUCell(width, width) if recurrent else None
        hidden = width + (2 if role == 1 else 0)
        self.condition = nn.Sequential(nn.Linear(hidden, width), nn.Tanh())
        self.mean = nn.Linear(width, nu)
        self.value = nn.Linear(width, 1)
        self.log_std = nn.Parameter(torch.full((nu,), -0.6))

    def features(self, state, previous, remaining, belief):
        if self.legacy_p2:
            raise ValueError("This P2 checkpoint used primal timing. Train a simultaneous-move opponent.")
        values = [state, previous, np.atleast_1d(remaining), belief]
        return np.concatenate(values).astype(np.float32)

    def forward(self, inputs, old_h, kind):
        h = self.encoder(inputs)
        if self.memory is not None:
            h = self.memory(h, old_h)
        features = h
        if self.role == 1:
            features = torch.cat(
                (h, torch.nn.functional.one_hot(kind, num_classes=2).to(h.dtype)),
                dim=-1,
            )
        features = self.condition(features)
        dist = torch.distributions.Normal(
            self.mean(features), self.log_std.clamp(-3, 0.5).exp()
        )
        return dist, self.value(features).squeeze(-1), h

    def act(self, features, h, kind, rng):
        device = self.log_std.device
        with torch.no_grad():
            x = torch.as_tensor(features, device=device)
            old_h = torch.as_tensor(h, device=device)
            dist, value, h_new = self(x, old_h, torch.tensor(kind, device=device))
            z = dist.mean + dist.stddev * x.new_tensor(rng.normal(size=dist.mean.shape))
            # Actuator precision is float64. Invert the emitted command for likelihood evaluation.
            command = np.clip(
                np.tanh(z.cpu().numpy().astype(float)), -1 + 1e-12, 1 - 1e-12
            )
            z = x.new_tensor(np.arctanh(command))
            lp = dist.log_prob(z).sum()
            record = (
                features,
                h.copy(),
                kind,
                z.cpu().numpy(),
                float(lp),
                float(value),
            )
            return command, h_new.cpu().numpy(), record

    def posterior(self, prior, features, h, observed):
        device = self.log_std.device
        with torch.no_grad():
            x = torch.as_tensor(features, device=device).expand(2, -1)
            history = torch.as_tensor(h, device=device).expand(2, -1)
            dist, _, _ = self(x, history, torch.arange(2, device=device))
            z = x.new_tensor(np.arctanh(np.clip(observed, -1 + 1e-12, 1 - 1e-12)))
            # The tanh Jacobian is common to both types at the same observed control.
            return update_belief(prior, dist.log_prob(z).sum(-1).cpu().numpy())


class Learners(nn.Module):
    def __init__(self, task, method, width, device, legacy_p2=False):
        super().__init__()
        self.p1 = ActorCritic(task.nx, task.nu, 1, width, method == "recurrent")
        self.p2 = ActorCritic(task.nx, task.nu, 2, width, method == "recurrent", legacy_p2)
        self.to(device)


def with_advantages(records, costs, role):
    rewards = np.asarray(costs) * (-1 if role == 1 else 1)
    values = [r[-1] for r in records] + [0.0]
    adv = np.zeros(len(records))
    carry = 0.0
    for i in reversed(range(len(records))):
        carry = rewards[i] + values[i + 1] - values[i] + 0.95 * carry
        adv[i] = carry
    return [(*row, adv[i], adv[i] + values[i]) for i, row in enumerate(records)]


def ppo_update(actor, episodes, opt, rng, epochs=3):
    rows = [row for episode in episodes for row in episode]
    boundaries = np.cumsum([0] + [len(episode) for episode in episodes])
    device = actor.log_std.device
    inputs, h, kind, z, old_lp, old_value, adv, returns = [
        torch.as_tensor(np.asarray(c), device=device) for c in zip(*rows)
    ]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
    total = 0.0
    count = 0
    for _ in range(epochs):
        if actor.recurrent:
            batches = [
                np.arange(boundaries[i], boundaries[i + 1])
                for i in rng.permutation(len(episodes))
            ]
        else:
            batches = np.array_split(
                rng.permutation(len(rows)), max(1, math.ceil(len(rows) / 128))
            )
        for ix in batches:
            idx = torch.as_tensor(ix, device=device)
            if actor.recurrent:
                # Recompute the whole trajectory under the current weights, including
                # the dependence of later decisions on the earlier public history.
                hidden = torch.zeros_like(h[ix[0]])
                log_probs = []
                values = []
                entropies = []
                for j in ix:
                    dist, v, hidden = actor(inputs[j], hidden, kind[j])
                    log_probs.append(dist.log_prob(z[j]).sum())
                    values.append(v)
                    entropies.append(dist.entropy().sum())
                new_lp = torch.stack(log_probs)
                value = torch.stack(values)
                entropy = torch.stack(entropies).mean()
            else:
                dist, value, _ = actor(inputs[idx], h[idx], kind[idx])
                new_lp = dist.log_prob(z[idx]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()
            ratio = (new_lp - old_lp[idx]).clamp(-20, 20).exp()
            a = adv[idx]
            surrogate = torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)
            loss = (
                -surrogate.mean()
                + 0.5 * ((value - returns[idx]) ** 2).mean()
                - 0.005 * entropy
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            count += 1
    return total / count
