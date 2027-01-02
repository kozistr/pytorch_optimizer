import math
from collections import defaultdict
from itertools import chain

import torch

from pytorch_optimizer.base.exception import NoComplexParameterError, NoSparseGradientError
from pytorch_optimizer.base.optimizer import BaseOptimizer
from pytorch_optimizer.base.type import Betas, Closure, DataFormat, Defaults, Loss, ParamGroup, ParamsT
from pytorch_optimizer.optimizer.utils.distributed import full_tensor, shard_like
from pytorch_optimizer.optimizer.utils.foreach import foreach_add_
from pytorch_optimizer.optimizer.utils.matrix import DTensor, has_dtensor, qr_basis
from pytorch_optimizer.optimizer.utils.precision import master_weight, store_master_weight
from pytorch_optimizer.optimizer.utils.shape import merge_small_dims


class SOAP(BaseOptimizer):
    """Adam updates in Shampoo preconditioner eigenbases.

    Args:
        params: Parameters to optimize or dictionaries defining parameter groups.
        lr: Learning rate.
        betas: Decay rates for the first and second moments.
        shampoo_beta: Decay rate for preconditioner statistics. `None` uses `beta2`.
        weight_decay: Weight decay coefficient.
        precondition_frequency: Number of steps between eigenbasis updates.
        max_precondition_dim: Largest dimension to precondition. Larger dimensions use an identity transform.
        merge_dims: Whether to merge dimensions of the preconditioner.
        precondition_1d: Whether to precondition 1D gradients.
        correct_bias: Whether to correct bias in Adam.
        normalize_gradient: Whether to normalize the gradients.
        data_format: Tensor layout for dimension merging: `'channels_first'` (NCHW) or `'channels_last'` (NHWC).
        eps: Term added to the denominator to improve numerical stability.
        maximize: Maximize the objective instead of minimizing it.
        foreach: Batch equal-shaped matrices. `None` enables batching on CUDA.
        master_weight_bits: Set to `32` for exact FP32 accumulation on BF16 parameters.

    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-3,
        betas: Betas = (0.95, 0.95),
        shampoo_beta: float | None = None,
        weight_decay: float = 1e-2,
        precondition_frequency: int = 10,
        max_precondition_dim: int = 10000,
        merge_dims: bool = False,
        precondition_1d: bool = False,
        correct_bias: bool = True,
        normalize_gradient: bool = False,
        data_format: DataFormat = 'channels_first',
        eps: float = 1e-8,
        maximize: bool = False,
        foreach: bool | None = None,
        master_weight_bits: int | None = None,
        **kwargs,
    ):
        self.validate_learning_rate(lr)
        self.validate_betas(betas)
        self.validate_non_negative(shampoo_beta, 'shampoo_beta')
        self.validate_non_negative(weight_decay, 'weight_decay')
        self.validate_positive(precondition_frequency, 'precondition_frequency')
        self.validate_positive(max_precondition_dim, 'max_precondition_dim')
        self.validate_non_negative(eps, 'eps')

        self.data_format = data_format
        self.maximize = maximize

        defaults: Defaults = {
            'lr': lr,
            'betas': betas,
            'shampoo_beta': shampoo_beta,
            'weight_decay': weight_decay,
            'precondition_frequency': precondition_frequency,
            'max_precondition_dim': max_precondition_dim,
            'merge_dims': merge_dims,
            'precondition_1d': precondition_1d,
            'correct_bias': correct_bias,
            'normalize_gradient': normalize_gradient,
            'eps': eps,
            'foreach': foreach,
            'master_weight_bits': master_weight_bits,
            'projected_momentum': True,
        }

        super().__init__(params, defaults)
        for group in self.param_groups:
            if group['master_weight_bits'] not in (None, 32):
                raise ValueError('master_weight_bits must be None or 32')

    def __str__(self) -> str:
        return 'SOAP'

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            if group.get('projected_momentum'):
                continue

            for p in group['params']:
                state = self.state.get(p)
                if state:
                    state['exp_avg'] = self.project(
                        state['exp_avg'], state, group['merge_dims'], group['max_precondition_dim']
                    )
            group['projected_momentum'] = True

    def merge_dims(self, grad: torch.Tensor, max_precondition_dim: int) -> torch.Tensor:
        """Merge dimensions after converting channels-last tensors to channels-first."""
        if self.data_format == 'channels_last' and grad.dim() == 4:
            grad = grad.permute(0, 3, 1, 2)

        return grad.reshape(merge_small_dims(grad.size(), max_precondition_dim))

    def init_group(self, group: ParamGroup, **kwargs) -> None:
        if 'step' not in group:
            group['step'] = 0

        _, beta2 = group['betas']

        for p in group['params']:
            if p.grad is None:
                continue

            grad = p.grad
            if grad.is_sparse:
                raise NoSparseGradientError(str(self))

            if torch.is_complex(p):
                raise NoComplexParameterError(str(self))

            state = self.state[p]

            if len(state) == 0:
                state['exp_avg'] = torch.zeros_like(grad)
                state['exp_avg_sq'] = torch.zeros_like(grad)

                grad = full_tensor(grad)
                self.init_pre_conditioner(
                    grad,
                    state,
                    precondition_frequency=group['precondition_frequency'],
                    shampoo_beta=group['shampoo_beta'] if group['shampoo_beta'] is not None else beta2,
                    max_precondition_dim=group['max_precondition_dim'],
                    precondition_1d=group['precondition_1d'],
                    merge_dims=group['merge_dims'],
                )

                self.update_pre_conditioner(
                    grad,
                    state,
                    step=group['step'],
                    max_precondition_dim=group['max_precondition_dim'],
                    precondition_1d=group['precondition_1d'],
                    merge_dims=group['merge_dims'],
                )

    def project(
        self,
        grad: torch.Tensor,
        state,
        merge_dims: bool = False,
        max_precondition_dim: int = 10000,
        project_type: str = 'forward',
    ) -> torch.Tensor:
        original_shape = grad.shape
        permuted_shape = original_shape

        do_permute: bool = self.data_format == 'channels_last' and len(original_shape) == 4

        if merge_dims:
            if do_permute:
                permuted_shape = grad.permute(0, 3, 1, 2).shape

            grad = self.merge_dims(grad, max_precondition_dim)

        if len(state['Q']) == 2:
            left, right = state['Q']
            if len(left) > 0:
                grad = (left.mT if project_type == 'forward' else left) @ grad
            if len(right) > 0:
                grad = grad @ (right if project_type == 'forward' else right.mT)
        else:
            for mat in state['Q']:
                if len(mat) > 0:
                    grad = torch.tensordot(grad, mat, dims=[[0], [0 if project_type == 'forward' else 1]])
                else:
                    grad = grad.movedim(0, -1)

        if merge_dims:
            grad = grad.reshape(permuted_shape).permute(0, 2, 3, 1) if do_permute else grad.reshape(original_shape)

        return grad

    @staticmethod
    def get_orthogonal_matrix(mat: torch.Tensor) -> list[torch.Tensor]:
        matrices: list = []
        for m in mat:
            if len(m) == 0:
                matrices.append([])
                continue

            try:
                _, q = torch.linalg.eigh(m + 1e-30 * torch.eye(m.shape[0], device=m.device, dtype=m.dtype))
            except Exception:  # pragma: no cover
                _, q = torch.linalg.eigh(
                    m.to(torch.float64) + 1e-30 * torch.eye(m.shape[0], device=m.device, dtype=torch.float64)
                )
                q = q.to(m.dtype)

            q = torch.flip(q, dims=[1])
            matrices.append(q)

        return matrices

    def get_orthogonal_matrix_qr(self, state, max_precondition_dim: int = 10000, merge_dims: bool = False):
        """Compute the eigenbases of the preconditioner using one round of power iteration."""
        original_shape = state['exp_avg_sq'].shape
        permuted_shape = original_shape
        if self.data_format == 'channels_last' and len(original_shape) == 4:
            permuted_shape = state['exp_avg_sq'].permute(0, 3, 1, 2).shape

        exp_avg_sq = state['exp_avg_sq']
        if merge_dims:
            exp_avg_sq = self.merge_dims(exp_avg_sq, max_precondition_dim)

        matrices = []
        batch = exp_avg_sq.ndim - len(state['Q'])
        for ind, (m, o) in enumerate(zip(state['GG'], state['Q'])):
            if len(m) == 0:
                matrices.append([])
                continue

            dtype = torch.float64 if m.dtype == torch.float64 else torch.float32
            matrix_product = (m @ o).to(dtype)
            est_eig = (o * matrix_product).sum(dim=-2)
            scale = est_eig.abs().amax(dim=-1, keepdim=True)

            # Keep the old basis in directions where QR would otherwise depend on roundoff.
            lift = scale * min(64 * o.size(-1) * torch.finfo(dtype).eps, 0.125)
            matrix_product.addcmul_(o, lift.unsqueeze(-2))
            est_eig.masked_fill_(est_eig.abs() <= lift, 0.0)
            sort_idx = torch.argsort(est_eig, dim=-1, descending=True, stable=True)
            power_iter = matrix_product.gather(-1, sort_idx.unsqueeze(-2).expand_as(matrix_product))
            if batch:
                index = sort_idx.unsqueeze(1 if ind == 1 else -1).expand_as(exp_avg_sq)
                exp_avg_sq = exp_avg_sq.gather(ind + 1, index)
            else:
                exp_avg_sq = exp_avg_sq.index_select(ind, sort_idx)

            q = qr_basis(power_iter).to(o.dtype)
            q = torch.where(scale.unsqueeze(-2) == 0, o, q)
            matrices.append(q)

        if merge_dims:
            if self.data_format == 'channels_last' and len(original_shape) == 4:
                exp_avg_sq = exp_avg_sq.reshape(permuted_shape).permute(0, 2, 3, 1)
            else:
                exp_avg_sq = exp_avg_sq.reshape(original_shape)

        state['exp_avg_sq'] = exp_avg_sq
        momentum = self.project(state['exp_avg'], state, merge_dims, max_precondition_dim, 'backward')
        state['exp_avg'] = self.project(momentum, {'Q': matrices}, merge_dims, max_precondition_dim)

        return matrices

    def init_pre_conditioner(
        self,
        grad,
        state,
        precondition_frequency: int = 10,
        shampoo_beta: float = 0.95,
        max_precondition_dim: int = 10000,
        precondition_1d: bool = False,
        merge_dims: bool = False,
    ) -> None:
        state['GG'] = []
        if grad.dim() == 1:
            if not precondition_1d or grad.shape[0] > max_precondition_dim:
                state['GG'].append([])
            else:
                state['GG'].append(torch.zeros(grad.shape[0], grad.shape[0], device=grad.device, dtype=grad.dtype))
        else:
            if merge_dims:
                grad = self.merge_dims(grad, max_precondition_dim)

            for sh in grad.shape:
                if sh > max_precondition_dim:
                    state['GG'].append([])
                else:
                    state['GG'].append(torch.zeros(sh, sh, device=grad.device, dtype=grad.dtype))

        state['Q'] = None
        state['precondition_frequency'] = precondition_frequency
        state['shampoo_beta'] = shampoo_beta

    def update_pre_conditioner(
        self,
        grad,
        state,
        step: int,
        max_precondition_dim: int = 10000,
        precondition_1d: bool = False,
        merge_dims: bool = False,
    ) -> None:
        if grad.dim() == 1:
            if precondition_1d and grad.shape[0] <= max_precondition_dim:
                state['GG'][0].lerp_(
                    (grad.unsqueeze(1) @ grad.unsqueeze(0)).to(state['GG'][0].dtype),
                    weight=1.0 - state['shampoo_beta'],
                )
        elif len(state['GG']) == 2 and not merge_dims:
            left, right = state['GG']
            if len(left) > 0:
                left.lerp_(grad @ grad.mT, weight=1.0 - state['shampoo_beta'])
            if len(right) > 0:
                right.lerp_(grad.mT @ grad, weight=1.0 - state['shampoo_beta'])
        else:
            if merge_dims:
                grad = self.merge_dims(grad, max_precondition_dim)

            for idx, dim in enumerate(grad.shape):
                if dim <= max_precondition_dim:
                    outer_product = torch.tensordot(
                        grad,
                        grad,
                        dims=[[*chain(range(idx), range(idx + 1, len(grad.shape)))]] * 2,
                    )

                    state['GG'][idx].lerp_(
                        outer_product.to(state['GG'][idx].dtype), weight=1.0 - state['shampoo_beta']
                    )

        if state['Q'] is None:
            state['Q'] = self.get_orthogonal_matrix(state['GG'])

        if step > 0 and step % state['precondition_frequency'] == 0:
            state['Q'] = self.get_orthogonal_matrix_qr(state, max_precondition_dim, merge_dims)

    def _update(self, group: ParamGroup, state: dict, grad: torch.Tensor, step: int) -> torch.Tensor:
        beta1, beta2 = group['betas']
        merge_dims, max_dim = group['merge_dims'], group['max_precondition_dim']
        projected = self.project(grad, state, merge_dims, max_dim)
        exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
        exp_avg.lerp_(projected, weight=1.0 - beta1)
        exp_avg_sq.lerp_(projected.square(), weight=1.0 - beta2)

        update = self.project(exp_avg / exp_avg_sq.sqrt().add_(group['eps']), state, merge_dims, max_dim, 'backward')
        if group['normalize_gradient']:
            dims = (-2, -1) if len(state['Q']) == 2 and not merge_dims else tuple(range(update.ndim))
            update.div_(update.square().mean(dim=dims, keepdim=True).sqrt_().add_(group['eps']))

        self.update_pre_conditioner(grad, state, step, max_dim, group['precondition_1d'], merge_dims)
        return update

    def _step_batch(self, group: ParamGroup, params: list[torch.Tensor], step: int, step_size: float) -> None:
        if len(params) == 1:
            p = params[0]
            state = self.state[p]
            if has_dtensor and isinstance(p, DTensor):
                working = {**state, **{key: full_tensor(state[key]) for key in ('exp_avg', 'exp_avg_sq')}}
                update = shard_like(self._update(group, working, full_tensor(p.grad), step), p)
                for key in ('exp_avg', 'exp_avg_sq'):
                    state[key].copy_(shard_like(working[key], p))
                state['Q'] = working['Q']
            else:
                update = self._update(group, state, p.grad, step)
            weight = master_weight(p, state, group)
            weight.add_(update, alpha=-step_size)
            self.apply_weight_decay(weight, p.grad, group['lr'], group['weight_decay'], True, False)
            store_master_weight(p, state, weight)
            return

        states = [self.state[p] for p in params]
        batch = {**states[0]}
        for key in ('exp_avg', 'exp_avg_sq'):
            batch[key] = torch.stack([state[key] for state in states])
        for key in ('GG', 'Q'):
            batch[key] = [
                torch.stack([state[key][axis] for state in states]) if len(mat) > 0 else []
                for axis, mat in enumerate(states[0][key])
            ]

        update = self._update(group, batch, torch.stack([p.grad for p in params]), step)
        weights = [master_weight(p, state, group) for p, state in zip(params, states)]
        foreach_add_(weights, list(update.unbind()), alpha=-step_size)
        self.apply_weight_decay_foreach(weights, [], group['lr'], group['weight_decay'], True, False)
        for p, state, weight in zip(params, states, weights):
            store_master_weight(p, state, weight)

        for key in ('exp_avg', 'exp_avg_sq'):
            torch._foreach_copy_([state[key] for state in states], list(batch[key].unbind()))
        keys = ('GG', 'Q') if step % states[0]['precondition_frequency'] == 0 else ('GG',)
        for key in keys:
            for axis, mat in enumerate(batch[key]):
                if len(mat) > 0:
                    torch._foreach_copy_([state[key][axis] for state in states], list(mat.unbind()))

    @torch.no_grad()
    def step(self, closure: Closure = None) -> Loss:
        loss: Loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            self.init_group(group)
            group['step'] += 1

            if group['step'] == 1:
                continue

            beta1, beta2 = group['betas']

            step: int = group['step'] - 1
            step_size: float = group['lr']
            if group['correct_bias']:
                bias_correction1: float = self.debias(beta1, step)
                bias_correction2_sq: float = math.sqrt(self.debias(beta2, step))

                step_size *= bias_correction2_sq / bias_correction1

            use_foreach = not group['merge_dims'] and self.can_use_foreach(
                group, group.get('foreach'), default_on_cuda=True
            )
            batches: dict[tuple, list[torch.Tensor]] = defaultdict(list)
            for p in group['params']:
                if p.grad is None:
                    continue

                self.maximize_gradient(p.grad, maximize=self.maximize)
                if use_foreach and p.ndim == 2 and not (has_dtensor and isinstance(p, DTensor)):
                    batches[p.device, p.dtype, p.shape].append(p)
                else:
                    self._step_batch(group, [p], step, step_size)

            for params in batches.values():
                self._step_batch(group, params, step, step_size)

        return loss
