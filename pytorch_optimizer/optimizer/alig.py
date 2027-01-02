from collections.abc import Callable, Iterable

import torch

from pytorch_optimizer.base.exception import NoClosureError, NoSparseGradientError
from pytorch_optimizer.base.optimizer import BaseOptimizer
from pytorch_optimizer.base.type import Closure, Defaults, Loss, ParamGroup, ParamsT
from pytorch_optimizer.optimizer.utils.distributed import mean_loss
from pytorch_optimizer.optimizer.utils.foreach import foreach_add_, group_tensors_by_device_and_dtype
from pytorch_optimizer.optimizer.utils.gradient import get_global_gradient_norm


@torch.no_grad()
def l2_projection(parameters: Iterable[torch.Tensor], max_norm: float = 1e2) -> None:
    """Project parameters onto an L2 ball in place."""
    parameters = list(parameters or [])
    global_norm = torch.sqrt(sum(p.norm().pow(2) for p in parameters))
    if global_norm > max_norm:
        ratio = max_norm / global_norm
        for param in parameters or []:
            param.mul_(ratio)


class AliG(BaseOptimizer):
    """Gradient steps scaled by loss with an optional learning rate cap.

    Args:
        params: Parameters to optimize or dictionaries defining parameter groups.
        max_lr: Maximum learning rate.
        projection_fn: Projection function to enforce constraints.
        momentum: Momentum factor.
        adjusted_momentum: If True, use PyTorch like momentum instead of standard Nesterov momentum.
        maximize: Maximize the objective instead of minimizing it.
        foreach: Use batched tensor operations. `None` enables them for supported parameter groups.

    """

    _supports_compiled_foreach = True

    def __init__(
        self,
        params: ParamsT,
        max_lr: float | torch.Tensor | None = None,
        projection_fn: Callable | None = None,
        momentum: float = 0.0,
        adjusted_momentum: bool = False,
        maximize: bool = False,
        foreach: bool | None = None,
        **kwargs,
    ):
        self.validate_learning_rate(max_lr)
        self.validate_range(momentum, 'momentum', 0.0, 1.0)

        self.projection_fn = projection_fn
        self.maximize = maximize

        defaults: Defaults = {
            'max_lr': max_lr, 'adjusted_momentum': adjusted_momentum, 'momentum': momentum, 'foreach': foreach,
        }

        super().__init__(params, defaults)

        if self.projection_fn is not None:
            self.projection_fn()

    def __str__(self) -> str:
        return 'AliG'

    def init_group(self, group: ParamGroup, **kwargs) -> None:
        if 'step' not in group:
            group['step'] = 0

        momentum: float = kwargs.get('momentum', 0.9)

        for p in group['params']:
            if p.grad is None:
                continue

            grad = p.grad
            if grad.is_sparse:
                raise NoSparseGradientError(str(self))

            state = self.state[p]

            if len(state) == 0 and momentum > 0.0:
                state['momentum_buffer'] = torch.zeros_like(p)

    @torch.no_grad()
    def compute_step_size(self, loss: float | torch.Tensor) -> torch.Tensor:
        """Divide the loss by the sum of squared gradient norms plus a stability term."""
        global_grad_norm = get_global_gradient_norm(self.param_groups)
        global_grad_norm.add_(1e-6)

        return (mean_loss(loss, self.param_groups) / global_grad_norm).reshape(())

    def _step_foreach(
        self,
        group: ParamGroup,
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        buffers: list[torch.Tensor],
    ) -> None:
        step_size, momentum = group['lr'], group['momentum']

        if self.maximize:
            torch._foreach_neg_(grads)

        foreach_add_(params, grads, alpha=-step_size)

        if buffers:
            torch._foreach_mul_(buffers, momentum)

            if group['adjusted_momentum']:
                torch._foreach_sub_(buffers, grads)
                foreach_add_(params, buffers, alpha=step_size * momentum)
            else:
                foreach_add_(buffers, grads, alpha=-step_size)
                torch._foreach_add_(params, buffers, alpha=momentum)

    @torch.no_grad()
    def step(self, closure: Closure = None) -> Loss:
        if closure is None:
            raise NoClosureError('AliG', '(e.g. `optimizer.step(lambda: float(loss))`).')

        loss = closure()

        unclipped = self.compute_step_size(loss)

        for group in self.param_groups:
            momentum = group['momentum']

            self.init_group(group, momentum=momentum)
            group['step'] += 1

            max_lr = group['max_lr']
            step_size = unclipped.clamp_max(max_lr).reshape(()) if max_lr is not None else unclipped
            group['step_size'] = step_size

            if self.can_use_foreach(group, group.get('foreach')):
                params, grads, state_dict = self.collect_trainable_params(
                    group, self.state, state_keys=['momentum_buffer'] if momentum > 0.0 else []
                )

                for batch in group_tensors_by_device_and_dtype(params, grads, state_dict):
                    self._step_foreach(
                        {**group, 'lr': step_size}, batch['params'], batch['grads'], batch.get('momentum_buffer', [])
                    )

                if self.projection_fn is not None:
                    self.projection_fn()

                continue

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad

                self.maximize_gradient(grad, maximize=self.maximize)

                state = self.state[p]

                p, grad, buffer = self.view_as_real(p, grad, state.get('momentum_buffer', None))

                p.addcmul_(grad, step_size, value=-1.0)

                if buffer is not None:
                    if group['adjusted_momentum']:
                        buffer.mul_(momentum).sub_(grad)
                        p.addcmul_(buffer, step_size, value=momentum)
                    else:
                        buffer.mul_(momentum).addcmul_(grad, step_size, value=-1.0)
                        p.add_(buffer, alpha=momentum)

            if self.projection_fn is not None:
                self.projection_fn()

        return loss
