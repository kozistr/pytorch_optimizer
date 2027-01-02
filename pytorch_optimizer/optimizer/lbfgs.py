import torch
import torch.distributed as dist

from pytorch_optimizer.optimizer.utils.distributed import full_tensor, mean_loss, shard_like
from pytorch_optimizer.optimizer.utils.matrix import DTensor, has_dtensor


class LBFGS(torch.optim.LBFGS):
    """PyTorch LBFGS with synchronized closure losses and support for sharded parameters."""

    def _gather_flat_grad(self):
        if not has_dtensor or not any(isinstance(p, DTensor) for p in self._params):
            return super()._gather_flat_grad()

        grads = []
        for p in self._params:
            grad = full_tensor(p.grad) if p.grad is not None else torch.zeros(p.shape, dtype=p.dtype, device=p.device)
            grads.append(torch.view_as_real(grad).reshape(-1) if grad.is_complex() else grad.reshape(-1))
        result = torch.cat(grads)
        return result.neg_() if self.param_groups[0].get('maximize') else result

    def _add_grad(self, step_size, update):
        if not has_dtensor or not any(isinstance(p, DTensor) for p in self._params):
            super()._add_grad(step_size, update)
            return

        offset = 0
        for p in self._params:
            size = p.numel() * (2 if p.is_complex() else 1)
            direction = update[offset : offset + size]
            if p.is_complex():
                direction = torch.view_as_complex(direction.reshape(-1, 2))
            p.add_(shard_like(direction.reshape_as(p), p), alpha=step_size)
            offset += size

    def step(self, closure):
        if not dist.is_initialized():
            return super().step(closure)

        def synchronized_closure():
            return mean_loss(closure(), self.param_groups)

        return super().step(synchronized_closure)
