import math
from collections.abc import Callable, Iterable
from contextlib import ExitStack

import torch
from torch.distributed import fsdp
from torch.nn.modules.module import register_module_forward_hook, register_module_forward_pre_hook
from torch.optim import SGD, Optimizer

from pytorch_optimizer.base.exception import NoClosureError, NoComplexParameterError, NoSparseGradientError
from pytorch_optimizer.base.optimizer import BaseOptimizer
from pytorch_optimizer.base.type import Closure, Defaults, OptimizerType, ParamGroup, ParamsT
from pytorch_optimizer.optimizer.utils.distributed import full_tensor, shard_like, shared_random
from pytorch_optimizer.optimizer.utils.foreach import foreach_copy_, group_tensors_by_device_and_dtype
from pytorch_optimizer.optimizer.utils.gradient import get_global_gradient_norm
from pytorch_optimizer.optimizer.utils.matrix import DTensor, has_dtensor


class SSAM(BaseOptimizer):
    """Make Sharpness-Aware Minimization Stronger: A Sparsified Perturbation Approach.

    Compute gradients at the current weights before calling `step()`. The closure
    must recompute the loss and gradients at the perturbed weights.
    Mask configuration applies globally to all parameter groups.

    Args:
        params: Parameters to optimize or dictionaries defining parameter groups.
        base_optimizer: Optimizer class to instantiate for the parameter update.
        rho: Radius of the neighborhood used to perturb parameters.
        sparsity: Fraction of parameter coordinates excluded from perturbations.
        update_freq: Number of optimizer steps between mask updates.
        drop_rate: Fraction of active mask coordinates to replace in SSAM-D.
        total_steps: Training duration for cosine decay of the drop rate. None uses a constant rate.
        fisher_closure: Callable yielding scalar per-sample losses at the current weights for SSAM-F. Supply fresh
            samples at each invocation and supply the callback again when restoring a checkpoint. None selects SSAM-D.
        perturb_eps: Stability constant for the perturbation norm.
        **kwargs (dict): Options for the base optimizer.

    """

    def __init__(
        self,
        params: ParamsT,
        base_optimizer: OptimizerType = SGD,
        rho: float = 0.05,
        sparsity: float = 0.5,
        update_freq: int = 100,
        drop_rate: float = 0.5,
        total_steps: int | None = None,
        fisher_closure: Callable[[], Iterable[torch.Tensor]] | None = None,
        perturb_eps: float = 1e-12,
        **kwargs,
    ):
        self.validate_non_negative(rho, 'rho')
        self.validate_range(sparsity, 'sparsity', 0.0, 1.0, '[]')
        self.validate_positive(update_freq, 'update_freq')
        self.validate_range(drop_rate, 'drop_rate', 0.0, 1.0, '[]')
        if total_steps is not None:
            self.validate_positive(total_steps, 'total_steps')
        self.validate_non_negative(perturb_eps, 'perturb_eps')

        self.fisher_closure = fisher_closure

        defaults: Defaults = {
            'rho': rho,
            'sparsity': sparsity,
            'update_freq': update_freq,
            'drop_rate': drop_rate,
            'total_steps': total_steps,
            'perturb_eps': perturb_eps,
            **kwargs,
        }
        super().__init__(params, defaults)

        self.base_optimizer: Optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    def __str__(self) -> str:
        return 'SSAM'

    def init_group(self, group: ParamGroup, **kwargs) -> None:
        group.setdefault('ssam_step', 0)

        for p in group['params']:
            if p.requires_grad and torch.is_complex(p):
                raise NoComplexParameterError(str(self))
            if p.grad is not None and p.grad.is_sparse:
                raise NoSparseGradientError(str(self))

    @staticmethod
    def _track_fisher_parameters(params: dict[torch.Tensor, torch.Tensor], hooks: ExitStack) -> None:
        # FSDP2 swaps in unsharded leaves between its forward hooks.
        pending = {}

        def before(module, _inputs):
            if isinstance(module, getattr(fsdp, 'FSDPModule', ())):
                pending[module] = {name: p for name, p in module.named_parameters() if p in params}

        def after(module, _inputs, _output):
            original = pending.pop(module, None)
            if not original:
                return
            for name, p in module.named_parameters():
                if name in original and p is not original[name]:
                    params[original[name]] = p

        hooks.enter_context(register_module_forward_pre_hook(before))
        hooks.enter_context(register_module_forward_hook(after))

    @torch.enable_grad()
    def _fisher_scores(
        self,
        params: list[torch.Tensor],
        fisher_closure: Callable[[], Iterable[torch.Tensor]],
    ) -> torch.Tensor:
        sizes = [p.numel() for p in params]
        flat = torch.zeros(sum(sizes), device=params[0].device, dtype=torch.float32)
        scores = [score.view_as(p) for score, p in zip(flat.split(sizes), params)]
        leaves = params

        num_samples = 0
        with ExitStack() as hooks:
            if has_dtensor and any(isinstance(p, DTensor) for p in params):
                tracked = {p: p for p in params}
                self._track_fisher_parameters(tracked, hooks)
                leaves = tracked.values()

            for loss in fisher_closure():
                num_samples += 1
                if not loss.requires_grad:
                    continue

                grads = torch.autograd.grad(loss, tuple(leaves), retain_graph=True, allow_unused=True)
                pairs = [
                    (score, full_tensor(grad).to(score)) for score, grad in zip(scores, grads) if grad is not None
                ]
                if pairs:
                    sample_scores, sample_grads = zip(*pairs)
                    torch._foreach_addcmul_(sample_scores, sample_grads, sample_grads)
                    del sample_grads
                del grads, pairs

        if num_samples == 0:
            raise ValueError('fisher_closure must yield at least one per-sample loss')

        # The common 1 / num_samples factor does not affect the top-k ranking.
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(flat)
        return flat

    def _update_mask(self, params: list[torch.Tensor], group: ParamGroup, initialize: bool) -> None:
        device = params[0].device
        numel = sum(p.numel() for p in params)
        keep = numel - math.ceil(numel * group['sparsity'])

        if keep in (numel, 0):
            mask = torch.full((numel,), keep == numel, dtype=torch.bool, device=device)
        elif self.fisher_closure is not None:
            mask = torch.zeros(numel, dtype=torch.bool, device=device)
            mask[self._fisher_scores(params, self.fisher_closure).topk(keep, sorted=False).indices] = True
        elif initialize:
            mask = torch.zeros(numel, dtype=torch.bool, device=device)
            mask[shared_random(torch.randperm(numel, device=device)[:keep])] = True
        else:
            drop_rate = group['drop_rate']
            if group['total_steps'] is not None:
                progress = min(group['ssam_step'] / group['total_steps'], 1.0)
                drop_rate *= (1.0 + math.cos(math.pi * progress)) / 2.0

            num_drop = min(int(keep * drop_rate), numel - keep)
            if num_drop == 0:
                return

            mask = torch.cat([full_tensor(self.state[p]['mask']).reshape(-1).to(device) for p in params])
            scores = torch.cat([
                full_tensor(p.grad).reshape(-1).to(device) if p.grad is not None
                else torch.zeros(p.numel(), device=device)
                for p in params
            ]).abs_()
            active, inactive = mask.nonzero().flatten(), (~mask).nonzero().flatten()
            drop = active[scores[active].topk(num_drop, largest=False, sorted=False).indices]
            grow = inactive[shared_random(torch.randperm(inactive.numel(), device=device)[:num_drop])]
            mask[drop] = False
            mask[grow] = True

        for p, part in zip(params, mask.split([p.numel() for p in params])):
            self.state[p]['mask'] = shard_like(part.reshape(p.shape).to(p.device), p)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        params = []
        initialize = False
        for group in self.param_groups:
            self.init_group(group)
            for p in group['params']:
                if p.requires_grad:
                    params.append(p)
                    initialize |= 'mask' not in self.state[p]
                elif self.state[p].pop('mask', None) is not None:
                    initialize = True

        if params:
            group = self.param_groups[0]
            if initialize or group['ssam_step'] % group['update_freq'] == 0:
                self._update_mask(params, group, initialize)

        perturb_eps = self.param_groups[0]['perturb_eps']
        grad_norm = get_global_gradient_norm(self.param_groups).sqrt_().squeeze_(0).add_(perturb_eps)
        if perturb_eps == 0.0:
            grad_norm.masked_fill_(grad_norm == 0.0, 1.0)

        for group in self.param_groups:
            scale = group['rho'] / grad_norm
            params = [p for p in group['params'] if p.grad is not None and p.requires_grad]

            if self.can_use_foreach(group, group.get('foreach'), dtypes=(torch.float32,), default_on_cuda=True):
                for batch in group_tensors_by_device_and_dtype(
                    params, [p.grad for p in params], {'masks': [self.state[p]['mask'] for p in params]}
                ):
                    saved = [torch.empty_like(p) for p in batch['params']]
                    foreach_copy_(saved, batch['params'])
                    for p, old_p in zip(batch['params'], saved):
                        self.state[p]['old_p'] = old_p

                    scaled_masks = torch._foreach_mul(batch['masks'], scale.to(batch['params'][0].device))
                    torch._foreach_addcmul_(batch['params'], batch['grads'], scaled_masks)

                continue

            for p in params:
                self.state[p]['old_p'] = p.clone()
                p.addcmul_(p.grad, self.state[p]['mask'] * scale.to(p.device))

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def _restore_weights(self) -> None:
        params = [p for group in self.param_groups for p in group['params'] if 'old_p' in self.state[p]]
        saved = [self.state[p].pop('old_p') for p in params]
        for batch in group_tensors_by_device_and_dtype(params, saved):
            foreach_copy_(batch['params'], batch['grads'])

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        self._restore_weights()
        self.base_optimizer.step()

        for group in self.param_groups:
            group['ssam_step'] += 1

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure: Closure = None):
        if closure is None:
            raise NoClosureError(str(self))

        try:
            self.first_step(zero_grad=True)
            with torch.enable_grad():
                loss = closure()
        except BaseException:
            self._restore_weights()
            raise

        self.second_step()

        return loss

    def state_dict(self) -> dict:
        state = super().state_dict()
        state['base_optimizer'] = self.base_optimizer.state_dict()
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        self.base_optimizer.load_state_dict(state_dict['base_optimizer'])
        self.param_groups = self.base_optimizer.param_groups
