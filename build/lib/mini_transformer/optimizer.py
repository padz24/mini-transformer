"""
Optimizers and Learning Rate Schedulers implemented in pure NumPy.
Upgraded in v0.2.0:
- Adam Optimizer with moment tracking, bias correction, weight decay.
- Global Gradient Norm Clipping & Value Clipping.
- Learning Rate Schedulers:
    * CosineAnnealingLR (with linear warmup and min_lr floor)
    * StepLR (decay by factor gamma every step_size steps)
    * ConstantLR
"""

import math
import numpy as np


class LRScheduler:
    """Base class for learning rate schedulers."""
    def __init__(self, optimizer, last_epoch: int = -1):
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.last_epoch = last_epoch
        self.current_lr = self.base_lr

    def step(self):
        self.last_epoch += 1
        self.current_lr = self.get_lr()
        self.optimizer.lr = self.current_lr
        return self.current_lr

    def get_lr(self) -> float:
        raise NotImplementedError


class CosineAnnealingWarmupLR(LRScheduler):
    """
    Cosine Annealing Learning Rate Schedule with Linear Warmup.
    - Linear warmup strictly increases during step < warmup_steps.
    - Reaches base_lr at step == warmup_steps.
    - Cosine decay down to min_lr at total_steps.
    """
    def __init__(
        self,
        optimizer,
        total_steps: int,
        min_lr: float = 1e-5,
        warmup_ratio: float = 0.1,
        warmup_steps: int = None,
        last_epoch: int = -1,
    ):
        self.total_steps = max(1, total_steps)
        self.min_lr = min_lr
        self.eta_min = min_lr
        self.warmup_ratio = warmup_ratio
        if warmup_steps is not None:
            self.warmup_steps = warmup_steps
        else:
            self.warmup_steps = max(1, int(total_steps * warmup_ratio))
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        step = self.last_epoch
        if self.warmup_steps > 0 and step < self.warmup_steps:
            progress = (step + 1) / self.warmup_steps
            return self.min_lr + (self.base_lr - self.min_lr) * progress
        elif step >= self.total_steps - 1:
            return self.min_lr
        else:
            decay_start = max(0, self.warmup_steps - 1)
            decay_total = max(1, (self.total_steps - 1) - decay_start)
            progress = (step - decay_start) / decay_total
            progress = min(max(progress, 0.0), 1.0)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))


class CosineAnnealingLR(LRScheduler):
    """
    Cosine Annealing Learning Rate Schedule with optional Linear Warmup:
    For epoch < warmup_steps:
        lr = base_lr * (epoch + 1) / warmup_steps
    For warmup_steps <= epoch <= total_steps:
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * (epoch - warmup) / (total - warmup)))
    For epoch > total_steps:
        lr = min_lr
    """
    def __init__(self, optimizer, total_steps: int, min_lr: float = 1e-5, warmup_steps: int = 0, last_epoch: int = -1):
        self.total_steps = max(1, total_steps)
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        step = self.last_epoch
        if step < self.warmup_steps:
            # Linear warmup
            return self.min_lr + (self.base_lr - self.min_lr) * ((step + 1) / max(1, self.warmup_steps))
        elif step >= self.total_steps - 1:
            return self.min_lr
        else:
            # Cosine decay phase
            progress = (step - self.warmup_steps) / max(1, (self.total_steps - 1 - self.warmup_steps))
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))


class StepLR(LRScheduler):
    """Decays the learning rate of optimizer by gamma every step_size epochs."""
    def __init__(self, optimizer, step_size: int, gamma: float = 0.5, min_lr: float = 1e-6, last_epoch: int = -1):
        self.step_size = max(1, step_size)
        self.gamma = gamma
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        factor = self.gamma ** (self.last_epoch // self.step_size)
        return max(self.min_lr, self.base_lr * factor)


class Adam:
    def __init__(
        self,
        params_and_grads,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        """
        params_and_grads: list of tuples (param_name, param_array, grad_array)
        """
        normalized = []
        for item in params_and_grads:
            if len(item) >= 3:
                normalized.append((item[0], item[1], item[2]))
            elif len(item) == 2:
                name, p = item
                g = getattr(p, "_grad", None)
                if g is None:
                    g = np.zeros_like(p)
                normalized.append((name, p, g))
        self.params_and_grads = normalized
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        # Moment buffers
        self.m = [np.zeros_like(p) for _, p, _ in self.params_and_grads]
        self.v = [np.zeros_like(p) for _, p, _ in self.params_and_grads]

    def clip_grad_norm(self, max_norm: float = 1.0) -> float:
        """
        Clips total gradient L2 norm across all parameters.
        Prevents exploding gradients in deep transformer architectures.
        """
        total_sq_norm = 0.0
        for _, _, grad in self.params_and_grads:
            total_sq_norm += np.sum(np.square(grad))
        total_norm = math.sqrt(total_sq_norm)

        if total_norm > max_norm and total_norm > 0:
            clip_coef = max_norm / (total_norm + 1e-6)
            for _, _, grad in self.params_and_grads:
                grad *= clip_coef

        return float(total_norm)

    def clip_grad_value(self, clip_value: float = 1.0) -> None:
        """Clips gradient values element-wise to [-clip_value, clip_value]."""
        for _, _, grad in self.params_and_grads:
            np.clip(grad, -clip_value, clip_value, out=grad)

    def step(self):
        """Performs a single Adam parameter update step."""
        self.t += 1
        # Bias-corrected learning rate
        lr_t = self.lr * math.sqrt(1.0 - self.beta2 ** self.t) / (1.0 - self.beta1 ** self.t)

        for i, (_, param, grad) in enumerate(self.params_and_grads):
            g = grad
            if self.weight_decay > 0.0:
                g = g + self.weight_decay * param

            # Update biased 1st and 2nd moment estimate
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g ** 2)

            # In-place parameter update
            param -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + self.eps)

    def zero_grad(self):
        """Zeros all parameter gradients in-place."""
        for _, _, grad in self.params_and_grads:
            grad.fill(0.0)


class SGD:
    def __init__(self, params_and_grads, lr: float = 0.01, momentum: float = 0.9, weight_decay: float = 0.0):
        normalized = []
        for item in params_and_grads:
            if len(item) >= 3:
                normalized.append((item[0], item[1], item[2]))
            elif len(item) == 2:
                name, p = item
                g = getattr(p, "_grad", None)
                if g is None:
                    g = np.zeros_like(p)
                normalized.append((name, p, g))
        self.params_and_grads = normalized
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.v = [np.zeros_like(p) for _, p, _ in self.params_and_grads]

    def clip_grad_norm(self, max_norm: float = 1.0) -> float:
        total_sq_norm = 0.0
        for _, _, grad in self.params_and_grads:
            total_sq_norm += np.sum(np.square(grad))
        total_norm = math.sqrt(total_sq_norm)

        if total_norm > max_norm and total_norm > 0:
            clip_coef = max_norm / (total_norm + 1e-6)
            for _, _, grad in self.params_and_grads:
                grad *= clip_coef
        return float(total_norm)

    def clip_grad_value(self, clip_value: float = 1.0) -> None:
        for _, _, grad in self.params_and_grads:
            np.clip(grad, -clip_value, clip_value, out=grad)

    def step(self):
        for i, (_, param, grad) in enumerate(self.params_and_grads):
            g = grad
            if self.weight_decay > 0.0:
                g = g + self.weight_decay * param
            self.v[i] = self.momentum * self.v[i] + self.lr * g
            param -= self.v[i]

    def zero_grad(self):
        for _, _, grad in self.params_and_grads:
            grad.fill(0.0)
