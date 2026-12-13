"""Three-stage routines from the ICML NumPy companion, with an iterate callback."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Game:
    transition: np.ndarray
    informed_input: np.ndarray
    uninformed_input: np.ndarray
    informed_costs: np.ndarray
    uninformed_costs: np.ndarray
    terminal_quadratics: np.ndarray
    terminal_linears: np.ndarray
    terminal_constants: np.ndarray
    step: float
    horizon: int


@dataclass
class Node:
    belief: np.ndarray
    quadratic: np.ndarray
    linear: np.ndarray
    constant: complex
    branches: list


@dataclass
class Branch:
    probability: complex
    child: Node
    feedback: np.ndarray
    offset: np.ndarray
    hessian: np.ndarray
    control_linear: np.ndarray
    control_constant: np.ndarray
    running_informed: np.ndarray
    running_uninformed: np.ndarray
    quadratic: np.ndarray
    linear: np.ndarray
    constant: complex


def value(node, state):
    return 0.5 * state @ node.quadratic @ state + node.linear @ state + node.constant


def build_tree(game, logits, prior):
    type_count = len(prior)
    informed_dimension = game.informed_input.shape[1]
    joint_input = np.concatenate([game.informed_input, game.uninformed_input], axis=1)

    def visit(node_index, depth, belief):
        if depth == game.horizon:
            return Node(
                belief,
                np.tensordot(belief, game.terminal_quadratics, axes=1),
                belief @ game.terminal_linears,
                belief @ game.terminal_constants,
                [],
            )
        weights = np.exp(
            logits[node_index] - np.max(logits[node_index].real, axis=1, keepdims=True)
        )
        signaling = weights / weights.sum(axis=1, keepdims=True)
        probabilities = belief @ signaling
        branches = []
        for branch_index in range(type_count):
            posterior = (
                belief * signaling[:, branch_index] / probabilities[branch_index]
            )
            child = visit(
                type_count * node_index + 1 + branch_index, depth + 1, posterior
            )
            running_informed = np.tensordot(posterior, game.informed_costs, axes=1)
            running_uninformed = np.tensordot(posterior, game.uninformed_costs, axes=1)
            stage_hessian = np.zeros(
                (joint_input.shape[1], joint_input.shape[1]), dtype=logits.dtype
            )
            stage_hessian[:informed_dimension, :informed_dimension] = (
                game.step * running_informed
            )
            stage_hessian[informed_dimension:, informed_dimension:] = (
                -game.step * running_uninformed
            )
            hessian = stage_hessian + joint_input.T @ child.quadratic @ joint_input
            control_linear = joint_input.T @ child.quadratic @ game.transition
            control_constant = joint_input.T @ child.linear
            solved_linear = np.linalg.solve(hessian, control_linear)
            solved_constant = np.linalg.solve(hessian, control_constant)
            quadratic = (
                game.transition.T @ child.quadratic @ game.transition
                - control_linear.T @ solved_linear
            )
            linear = (
                game.transition.T @ child.linear - control_linear.T @ solved_constant
            )
            constant = child.constant - 0.5 * control_constant @ solved_constant
            branches.append(
                Branch(
                    probabilities[branch_index],
                    child,
                    -solved_linear,
                    -solved_constant,
                    hessian,
                    control_linear,
                    control_constant,
                    running_informed,
                    running_uninformed,
                    quadratic,
                    linear,
                    constant,
                )
            )
        return Node(
            belief,
            sum(branch.probability * branch.quadratic for branch in branches),
            sum(branch.probability * branch.linear for branch in branches),
            sum(branch.probability * branch.constant for branch in branches),
            branches,
        )

    return visit(0, 0, prior)


def complex_step_gradient(objective, parameters):
    gradient = np.empty_like(parameters, dtype=float)
    for parameter_index in np.ndindex(parameters.shape):
        perturbed = parameters.astype(complex)
        perturbed[parameter_index] += 1e-25j
        gradient[parameter_index] = np.imag(objective(perturbed)) / 1e-25
    return gradient


def projected_backtracking(objective, initial, radius, iterations=100, callback=None):
    parameters = np.clip(initial, -radius, radius)
    losses = [float(np.real(objective(parameters)))]
    if callback:
        callback(parameters)
    accepted_steps = []
    mapping_norms = []
    for _iteration in range(iterations):
        gradient = complex_step_gradient(objective, parameters)
        step_size = 4.0
        for _backtrack in range(40):
            candidate = np.clip(parameters - step_size * gradient, -radius, radius)
            displacement = candidate - parameters
            candidate_loss = float(np.real(objective(candidate)))
            model_bound = (
                losses[-1]
                + np.sum(gradient * displacement)
                + np.sum(displacement**2) / (2 * step_size)
            )
            if candidate_loss <= model_bound + 1e-13:
                break
            step_size *= 0.5
        else:
            raise RuntimeError("Projected backtracking did not find a valid step.")
        mapping_norm = float(np.linalg.norm(displacement / step_size))
        parameters = candidate
        if callback:
            callback(parameters)
        losses.append(candidate_loss)
        accepted_steps.append(step_size)
        mapping_norms.append(mapping_norm)
        if mapping_norm < 1e-8:
            break
    return parameters, losses, accepted_steps, mapping_norms


def encode_actions(prototypes, separation):
    if separation <= 0 or prototypes.ndim != 2 or prototypes.shape[1] == 0:
        raise ValueError(
            "Action encoding requires a positive separation and nonempty control vectors."
        )
    encoded = []
    for prototype in prototypes:
        for candidate_index in range(len(prototypes)):
            candidate = prototype.copy()
            candidate[0] += 3 * candidate_index * separation
            if all(
                np.linalg.norm(candidate - previous) > separation
                for previous in encoded
            ):
                encoded.append(candidate)
                break
        else:
            raise RuntimeError("The finite action-encoding construction failed.")
    return np.asarray(encoded)


def encoding_penalty(node, informed_dimension, separation):
    if not node.branches:
        return 0.0
    penalty = 0.0
    for branch_index, branch in enumerate(node.branches):
        perturbation_bound = 3 * branch_index * separation
        informed_block = branch.hessian[:informed_dimension, :informed_dimension]
        cross_block = branch.hessian[:informed_dimension, informed_dimension:]
        uninformed_block = branch.hessian[informed_dimension:, informed_dimension:]
        reduced_hessian = informed_block - cross_block @ np.linalg.solve(
            uninformed_block, cross_block.T
        )
        edge_penalty = (
            0.5 * np.linalg.eigvalsh(reduced_hessian).max() * perturbation_bound**2
        )
        penalty += branch.probability * (
            edge_penalty
            + encoding_penalty(branch.child, informed_dimension, separation)
        )
    return float(np.real(penalty))


def executed_pair_cost(game, node, state, gains, offsets, separation, depth=0):
    if not node.branches:
        return float(value(node, state))
    informed_dimension = game.informed_input.shape[1]
    prototypes = np.array(
        [
            (branch.feedback @ state + branch.offset)[:informed_dimension]
            for branch in node.branches
        ]
    )
    encoded = encode_actions(prototypes, separation)
    expected_cost = 0.0
    for branch, informed_action in zip(node.branches, encoded):
        uninformed_action = gains[depth] @ state + offsets[depth]
        next_state = (
            game.transition @ state
            + game.informed_input @ informed_action
            + game.uninformed_input @ uninformed_action
        )
        stage_cost = (
            0.5
            * game.step
            * (
                informed_action @ branch.running_informed @ informed_action
                - uninformed_action @ branch.running_uninformed @ uninformed_action
            )
        )
        expected_cost += branch.probability * (
            stage_cost
            + executed_pair_cost(
                game, branch.child, next_state, gains, offsets, separation, depth + 1
            )
        )
    return float(expected_cost)
