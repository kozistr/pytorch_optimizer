import torch
from torch.nn.functional import softmax

from pytorch_optimizer.base.exception import NoComplexParameterError, NoSparseGradientError
from pytorch_optimizer.base.optimizer import BaseOptimizer
from pytorch_optimizer.base.type import Betas, Closure, Defaults, Loss, ParamGroup, ParamsT
from pytorch_optimizer.optimizer.utils.distributed import reduced, shard_like


class Adalite(BaseOptimizer):
    """Adaptive updates with factored moments and tensor wise trust ratios.

    Args:
        params: Parameters to optimize or dictionaries defining parameter groups.
        lr: Learning rate.
        betas: Decay rates for the first and second moments.
        weight_decay: Weight decay coefficient.
        weight_decouple: Apply weight decay to parameters instead of adding it to the gradient.
        fixed_decay: Apply decoupled weight decay without scaling it by the learning rate.
        g_norm_min: Lower bound for the gradient norm in the trust ratio.
        ratio_min: Lower bound for the parameter-to-gradient norm ratio.
        tau: Softmax temperature for row and column importance weights.
        eps1: Stability constant for adaptive updates.
        eps2: Lower bound for factored moment normalization denominators.
        maximize: Maximize the objective instead of minimizing it.

    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        betas: Betas = (0.9, 0.999),
        weight_decay: float = 1e-2,
        weight_decouple: bool = True,
        fixed_decay: bool = False,
        g_norm_min: float = 1e-10,
        ratio_min: float = 1e-4,
        tau: float = 1.0,
        eps1: float = 1e-6,
        eps2: float = 1e-10,
        maximize: bool = False,
        **kwargs,
    ):
        self.validate_learning_rate(lr)
        self.validate_betas(betas)
        self.validate_non_negative(weight_decay, 'weight_decay')
        self.validate_non_negative(eps1, 'eps1')
        self.validate_non_negative(eps2, 'eps2')

        self.maximize = maximize

        defaults: Defaults = {
            'lr': lr,
            'betas': betas,
            'weight_decay': weight_decay,
            'weight_decouple': weight_decouple,
            'fixed_decay': fixed_decay,
            'g_norm_min': g_norm_min,
            'ratio_min': ratio_min,
            'tau': tau,
            'eps1': eps1,
            'eps2': eps2,
            **kwargs,
        }

        super().__init__(params, defaults)

    def __str__(self) -> str:
        return 'Adalite'

    def init_group(self, group: ParamGroup, **kwargs) -> None:
        if 'step' not in group:
            group['step'] = 0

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
                matrix = p.reshape(p.size(0), -1) if p.ndim > 2 else p

                if len(p.shape) < 2:
                    state['m_avg'] = torch.zeros_like(p)
                    state['v_avg'] = torch.zeros_like(p)
                else:
                    state['v_avg_0'] = torch.zeros_like(matrix.mean(dim=1))
                    state['v_avg_1'] = torch.zeros_like(matrix.mean(dim=0))

                    state['m_avg_c'] = torch.zeros_like(matrix.mean(dim=1)[:, None])
                    state['m_avg_r'] = torch.zeros_like(matrix.mean(dim=0)[None, :])
                    state['m_avg_u'] = torch.zeros_like(matrix.mean().unsqueeze(0).unsqueeze(0))

    @torch.no_grad()
    def step(self, closure: Closure = None) -> Loss:
        loss: Loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            self.init_group(group)
            group['step'] += 1

            beta1, beta2 = group['betas']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad

                if grad.ndim > 2:
                    grad = grad.reshape(grad.size(0), -1)

                self.maximize_gradient(grad, maximize=self.maximize)

                state = self.state[p]

                if not group['weight_decouple']:
                    self.apply_weight_decay(
                        p.reshape_as(grad), grad, group['lr'], group['weight_decay'], False, group['fixed_decay']
                    )

                if sum(grad.shape) > 1:
                    trust_ratio = (p.norm() / grad.norm().clip(min=group['g_norm_min'])).clip(min=group['ratio_min'])
                    grad.mul_(trust_ratio)

                if len(grad.shape) < 2:
                    m = state['m_avg']
                    v = state['v_avg']
                else:
                    r, c = state['v_avg_0'][:, None], state['v_avg_1'][None, :]
                    v = (r * reduced(c)) / reduced(r.sum()).clamp(min=group['eps2'])
                    m = state['m_avg_c'] @ reduced(state['m_avg_u']) @ reduced(state['m_avg_r'])

                m.lerp_(grad, 1.0 - beta1)
                v.lerp_((grad - m).square(), 1.0 - beta2)

                v_avg = v / (1.0 - beta2 ** group['step'])

                if len(grad.shape) == 2:
                    row_mean, column_mean = v.mean(dim=1), reduced(v.mean(dim=0))
                    imp_c = softmax(row_mean, dim=0)[:, None]
                    imp_r = softmax(column_mean, dim=0)[None, :]
                    m.lerp_(grad, 1.0 - imp_c * imp_r)

                u = m.lerp(grad, 1.0 - beta1)

                if len(grad.shape) < 2:
                    state['m_avg'] = m
                    state['v_avg'] = v
                else:
                    state['v_avg_0'] = v.sum(dim=1)
                    state['v_avg_1'] = reduced(v.sum(dim=0)) / reduced(v.sum()).clamp(min=group['eps2'])

                    imp_c = softmax(row_mean / group['tau'], dim=-1)[:, None]
                    imp_r = softmax(column_mean / group['tau'], dim=-1)[None, :]

                    c = ((m * imp_r).sum(dim=1))[:, None]
                    r = reduced((m * imp_c).sum(dim=0))[None, :]

                    scale = reduced(c.square().sum()) * r.square().sum()
                    s = reduced(c.T @ m @ r.T) / scale.clamp(min=group['eps2'])

                    state['m_avg_c'] = c
                    state['m_avg_r'] = r
                    state['m_avg_u'] = s

                u.div_((v_avg + group['eps1']).sqrt())

                u = u.reshape(p.shape)

                if group['weight_decouple']:
                    self.apply_weight_decay(
                        p, None, group['lr'], group['weight_decay'], True, group['fixed_decay']
                    )

                p.add_(shard_like(u, p), alpha=-group['lr'])

        return loss
