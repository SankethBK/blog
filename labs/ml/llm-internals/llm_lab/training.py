"""Small, inspectable optimization helpers for the Milestone 2 labs."""

import torch
from torch import Tensor


POLAR_EXPRESS_COEFFICIENTS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def orthogonalize(matrix: Tensor, steps: int = 5, coefficients=None,
                  equilibrate_rows: bool = False, renormalize: bool = False) -> Tensor:
    """Apply a quintic matrix iteration without transposing the caller's matrix."""
    if coefficients is None:
        coefficients = ((3.4445, -4.7750, 2.0315),) * steps
    assert matrix.ndim == 2 and len(coefficients) == steps
    x = matrix.clone()
    if equilibrate_rows:
        target = x.norm() / matrix.shape[0] ** 0.5
        row_norms = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x = x * target / row_norms
    x = x / (x.norm() * 1.01 + 1e-6)
    tall = x.shape[0] > x.shape[1]
    for a, b, c in coefficients[:steps]:
        gram = x.mT @ x if tall else x @ x.mT
        correction = b * gram + c * (gram @ gram)
        x = a * x + (x @ correction if tall else correction @ x)
    if renormalize:
        target = min(matrix.shape) ** 0.5
        x = x * target / x.norm().clamp_min(1e-6)
    return x


class Muon(torch.optim.Optimizer):
    """A minimal single-process Muon for hidden matrices, without nanochat's extras."""

    def __init__(self, params, lr=0.02, momentum=0.9, steps=5):
        defaults = dict(lr=lr, momentum=momentum, steps=steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                assert parameter.ndim == 2
                state = self.state[parameter]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(parameter)
                buffer = state["momentum"]
                buffer.lerp_(parameter.grad, 1 - group["momentum"])
                update = parameter.grad.lerp(buffer, group["momentum"])
                update = orthogonalize(update, steps=group["steps"])
                scale = max(1.0, parameter.shape[0] / parameter.shape[1]) ** 0.5
                parameter.add_(update, alpha=-group["lr"] * scale)


def nanochat_muon_update(parameter: Tensor, gradient: Tensor, momentum_buffer: Tensor,
                         second_buffer: Tensor, lr=0.01, momentum=0.9,
                         weight_decay=0.01, beta2=0.9, steps=5):
    """Readable single-matrix equivalent of nanochat's pinned fused Muon kernel."""
    assert parameter.shape == gradient.shape == momentum_buffer.shape
    rows, columns = parameter.shape
    red_dim = -1 if rows >= columns else -2
    expected_second_shape = (rows, 1) if rows >= columns else (1, columns)
    assert second_buffer.shape == expected_second_shape

    momentum_buffer.lerp_(gradient, 1 - momentum)
    update = gradient.lerp(momentum_buffer, momentum)
    update = orthogonalize(
        update,
        steps=steps,
        coefficients=POLAR_EXPRESS_COEFFICIENTS,
        equilibrate_rows=True,
        renormalize=True,
    )

    polar = update.clone()
    current_mean = update.square().mean(dim=red_dim, keepdim=True)
    reduction_size = update.shape[red_dim]
    old_norm = (current_mean.sum() * reduction_size).sqrt()
    second_buffer.lerp_(current_mean, 1 - beta2)
    inverse_rms = second_buffer.clamp_min(1e-10).rsqrt()
    scaled_norm = ((current_mean * reduction_size) * inverse_rms.square()).sum().sqrt()
    final_scale = inverse_rms * old_norm / scaled_norm.clamp_min(1e-10)
    update = update * final_scale

    decay_mask = (update * parameter) >= 0
    effective_lr = lr * max(1.0, rows / columns) ** 0.5
    before = parameter.clone()
    parameter.sub_(effective_lr * update + effective_lr * weight_decay * parameter * decay_mask)
    return {
        "before": before,
        "polar": polar,
        "scaled_update": update,
        "decay_mask": decay_mask,
        "effective_lr": torch.tensor(effective_lr),
        "current_mean": current_mean,
        "old_norm": old_norm,
        "scaled_norm": scaled_norm,
    }
