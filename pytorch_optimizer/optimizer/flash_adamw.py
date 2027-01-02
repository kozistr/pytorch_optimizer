import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import torch
from torch import _inductor, nn

from pytorch_optimizer.base.exception import NoComplexParameterError, NoSparseGradientError
from pytorch_optimizer.base.optimizer import BaseOptimizer
from pytorch_optimizer.base.type import Betas, Closure, Defaults, Loss, ParamGroup, ParamsT
from pytorch_optimizer.optimizer.utils.distributed import full_tensor, nonempty_shards, shard_like
from pytorch_optimizer.optimizer.utils.foreach import (
    foreach_addcdiv_,
    group_tensors_by_device_and_dtype,
)
from pytorch_optimizer.optimizer.utils.precision import bf16_correction, get_bf16_master, set_bf16_master

GROUP_SIZE: int = 32
VALID_MASTER_WEIGHT_BITS: tuple[int | None, ...] = (None, 24, 32)
BITS_TO_BYTES: dict[int | None, int] = {None: 0, 24: 3, 32: 4}
DTYPE_WIDTHS: dict[torch.dtype, int] = {
    torch.int8: 1,
    torch.int16: 2,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
}


def _quantized_key(name: str) -> str:
    return f'{name}::quantized'


def _scales_key(name: str) -> str:
    return f'{name}::scales'


def quantize_state(
    tensor: torch.Tensor,
    signed: bool = True,
    sqrt: bool = False,
    softsign: bool = True,
    group_size: int = GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize optimizer state in groups with per group scales."""
    numel = tensor.numel()
    target_dtype = torch.int8 if signed else torch.uint8
    if numel == 0:
        scales = torch.empty((0,), dtype=torch.float16, device=tensor.device)
        return torch.empty_like(tensor, dtype=target_dtype), scales

    values = full_tensor(tensor.detach()).to(torch.float32).reshape(-1)
    if sqrt:
        values = values.clamp_min(0.0).sqrt()

    pad = (-numel) % group_size
    if pad > 0:
        values = torch.cat((values, values.new_zeros(pad)))

    groups = values.reshape(-1, group_size)
    scales = groups.abs().amax(dim=1).clamp_min(1e-12)
    normalized = groups / scales.unsqueeze(1)
    if softsign:
        normalized = 2.0 * normalized / (1.0 + normalized.abs())

    quant_max = 127.0 if signed else 255.0
    quant_min = -127.0 if signed else 0.0
    quantized = torch.round(normalized * quant_max).clamp_(quant_min, quant_max)
    quantized = quantized.reshape(-1)[:numel].reshape_as(tensor).to(target_dtype)
    return shard_like(quantized, tensor), scales.to(torch.float16)


def dequantize_state(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    signed: bool = True,
    sqrt: bool = False,
    softsign: bool = True,
    group_size: int = GROUP_SIZE,
) -> torch.Tensor:
    """Reconstruct a floating point optimizer state from quantized values and scales."""
    numel = quantized.numel()
    if numel == 0:
        return torch.empty_like(quantized, dtype=torch.float32)

    values = full_tensor(quantized).to(torch.float32).reshape(-1)
    pad = (-numel) % group_size
    if pad > 0:
        values = torch.cat((values, values.new_zeros(pad)))

    quant_max = 127.0 if signed else 255.0
    groups = values.reshape(-1, group_size) / quant_max
    if softsign:
        groups = groups / (2.0 - groups.abs()).clamp_min(1e-12)

    restored = groups * scales.to(torch.float32).reshape(-1, 1)
    restored = restored.reshape(-1)[:numel].reshape_as(quantized)
    return shard_like(restored.pow(2) if sqrt else restored, quantized)


def _state_spec(name: str) -> tuple[bool, bool, bool]:
    if name == 'exp_avg_sq':
        return False, True, False
    return True, False, True


def materialize_state(state: dict[str, Any], name: str) -> torch.Tensor:
    """Return an optimizer state tensor, decompressing it if needed."""
    if _quantized_key(name) in state:
        return dequantize_state(state[_quantized_key(name)], state[_scales_key(name)], *_state_spec(name))
    return state[name].to(dtype=torch.promote_types(state[name].dtype, torch.float32))


def store_state(
    state: dict[str, Any],
    name: str,
    tensor: torch.Tensor,
    quantize: bool,
    dtype: torch.dtype,
    inplace: bool = False,
) -> None:
    """Store an optimizer state tensor with optional quantization."""
    if quantize:
        quantized, scales = quantize_state(tensor, *_state_spec(name))
        if inplace:
            state[_quantized_key(name)].copy_(quantized)
            state[_scales_key(name)].copy_(scales)
        else:
            state[_quantized_key(name)] = quantized
            state[_scales_key(name)] = scales
        state.pop(name, None)
        return

    state[name] = tensor.to(dtype=dtype)
    state.pop(_quantized_key(name), None)
    state.pop(_scales_key(name), None)


def ulp_scale(narrow: torch.Tensor) -> torch.Tensor:
    """Compute the spacing between adjacent values for low precision parameters."""
    next_values = torch.nextafter(narrow.abs(), torch.full_like(narrow, float('inf')))
    return next_values.sub(narrow.abs()).to(torch.float32).mul_(0.5).clamp_min_(torch.finfo(torch.float32).tiny)


def compute_ecc_bits(fp32_param: torch.Tensor, narrow_param: torch.Tensor, master_byte_width: int) -> torch.Tensor:
    """Encode master weight residuals as error correction bits."""
    if fp32_param.dtype != torch.float32:
        raise ValueError(f'fp32_param must be float32, got {fp32_param.dtype}')
    if narrow_param.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f'narrow_param must be bf16 or fp16, got {narrow_param.dtype}')

    error_bytes = master_byte_width - narrow_param.element_size()
    if error_bytes == 1:
        error_dtype, signed_max = torch.int8, 127.0
    elif error_bytes == 2:
        error_dtype, signed_max = torch.int16, 32767.0
    else:
        raise ValueError(f'unsupported master byte width: {master_byte_width}')

    normalized_error = (fp32_param - narrow_param.to(torch.float32)) / ulp_scale(narrow_param)
    return torch.round(normalized_error.clamp_(-1.0, 1.0) * signed_max).to(error_dtype)


def reconstruct_fp32_param(param: torch.Tensor, error_bits: torch.Tensor) -> torch.Tensor:
    """Reconstruct float32 parameters from low precision weights and correction bits."""
    if param.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f'param must be bf16 or fp16, got {param.dtype}')
    if error_bits.dtype == torch.int8:
        signed_max = 127.0
    elif error_bits.dtype == torch.int16:
        signed_max = 32767.0
    else:
        raise ValueError(f'error_bits must be int8 or int16, got {error_bits.dtype}')

    return param.to(torch.float32).add(error_bits.to(torch.float32).div(signed_max).mul(ulp_scale(param)))


class FlashAdamW(BaseOptimizer):
    """AdamW with grouped 8-bit optimizer states and optional master weight error correction.

    Supports compressed checkpoints and low precision parameters through a portable
    PyTorch implementation of FlashOptim style updates.
    Float64 parameters retain their precision, with float64 arithmetic for unquantized moments.

    Args:
        params: Parameters to optimize or dictionaries defining parameter groups.
        lr: Learning rate.
        betas: Coefficients used for computing running averages of gradient and squared gradient.
        eps: Term added to the denominator to improve numerical stability.
        weight_decay: Weight decay coefficient.
        decouple_lr: Scale weight decay by `lr / initial_lr` instead of `lr`. Requires a positive
            `initial_lr` when applying nonzero weight decay at a positive learning rate.
        quantize: Store Adam moments as grouped 8-bit values plus fp16 scales.
        compress_state_dict: Save quantized states in checkpoints when `quantize` is enabled.
        master_weight_bits: Effective master weight precision for bf16/fp16 parameters. Supports `None`, `24`, and
            `32`. For BF16, `32` preserves the exact FP32 master weight.
        check_numerics: Raise if low precision parameter updates are unlikely to alter the master weight.
        fused: Placeholder for FlashOptim's Triton fused path. Currently unsupported in this portable backend.
        maximize: Maximize the objective instead of minimizing it.
        foreach: Batch unquantized FP32 updates with ordinary weight decay. `None` enables batching when supported.

    """

    _supports_compiled_foreach = True

    def __init__(
        self,
        params: ParamsT,
        lr: float | torch.Tensor = 1e-3,
        betas: Betas = (0.9, 0.999),
        weight_decay: float = 1e-2,
        decouple_lr: bool = False,
        quantize: bool = True,
        compress_state_dict: bool = True,
        master_weight_bits: int | None = None,
        check_numerics: bool = False,
        fused: bool = False,
        maximize: bool = False,
        eps: float = 1e-8,
        foreach: bool | None = None,
        **kwargs,
    ):
        self.validate_learning_rate(lr)
        self.validate_betas(betas)
        self.validate_non_negative(eps, 'eps')
        self.validate_non_negative(weight_decay, 'weight_decay')

        if master_weight_bits not in VALID_MASTER_WEIGHT_BITS:
            raise ValueError(f'master_weight_bits must be one of {VALID_MASTER_WEIGHT_BITS}')

        if fused:
            raise NotImplementedError('FlashAdamW fused Triton kernels are not available in this portable backend')

        self.maximize = maximize
        self.compress_state_dict = compress_state_dict
        self.check_numerics = check_numerics
        self.master_byte_width = BITS_TO_BYTES[master_weight_bits]
        self.param_absmax: dict[int, float] = {}

        defaults: Defaults = {
            'lr': lr,
            'betas': betas,
            'eps': eps,
            'weight_decay': weight_decay,
            'decouple_lr': decouple_lr,
            'quantize': quantize,
            'foreach': foreach,
            'master_byte_width': self.master_byte_width,
            **kwargs,
        }

        super().__init__(params, defaults)

        for group in self.param_groups:
            group.setdefault('initial_lr', group['lr'])

        if master_weight_bits is not None and all(
            p.dtype == torch.float32 for group in self.param_groups for p in group['params']
        ):
            raise ValueError('master_weight_bits has no effect when all parameters are fp32')

    def __str__(self) -> str:
        return 'FlashAdamW'

    def _compile_foreach(self, compile_kwargs: dict | None = None) -> None:
        super()._compile_foreach(compile_kwargs)

        compile_kwargs = dict(compile_kwargs or {})
        if compile_kwargs.get('backend', 'inductor') == 'inductor':
            options = {'emulate_precision_casts': True, 'eager_numerics.division_rounding': True}
            if not options.keys() <= set(_inductor.list_options()):
                return

            mode = compile_kwargs.pop('mode', None)
            mode_options = _inductor.list_mode_options(mode, compile_kwargs.get('dynamic', True)) if mode else {}
            compile_kwargs['options'] = {**mode_options, **(compile_kwargs.get('options') or {}), **options}

        self._compile_steps(self._step_parameter, compile_kwargs=compile_kwargs)

    def maybe_check_numerics(self, p: torch.Tensor, lr: float, master_byte_width: int) -> None:
        if not self.check_numerics or p.dtype == torch.float32 or lr == 0.0:
            return

        if id(p) not in self.param_absmax:
            self._cache_param_stats([p])

        max_abs = self.param_absmax[id(p)]
        if max_abs <= 0.0 or not math.isfinite(max_abs):
            return

        bits: int = max(DTYPE_WIDTHS[p.dtype], master_byte_width) * 8
        resolution: float = max_abs * 2.0 ** (-(bits - 1))

        if lr * 0.1 < resolution:
            raise ArithmeticError('learning rate is too small to update low-precision FlashAdamW parameters')

    def init_group(self, group: ParamGroup, **kwargs) -> None:
        if 'step' not in group:
            group['step'] = 0

        group.setdefault('initial_lr', group.get('lr'))

        for p in group['params']:
            if p.grad is None:
                continue

            grad = p.grad

            if grad.is_sparse:
                raise NoSparseGradientError(str(self))

            if torch.is_complex(p):
                raise NoComplexParameterError(str(self))

            state = self.state[p]
            if 'exp_avg' not in state and _quantized_key('exp_avg') not in state:
                store_state(state, 'exp_avg', torch.zeros_like(p, dtype=torch.float32), group['quantize'], p.dtype)
                store_state(state, 'exp_avg_sq', torch.zeros_like(p, dtype=torch.float32), group['quantize'], p.dtype)

            self._init_error_bits(p, state, group['master_byte_width'])

    @staticmethod
    def _init_error_bits(p: torch.Tensor, state: dict, master_byte_width: int) -> None:
        error_bytes = master_byte_width - DTYPE_WIDTHS[p.dtype]
        if error_bytes <= 0 or 'error_bits' in state:
            return

        if p.dtype == torch.bfloat16 and error_bytes == 2:
            state['error_bits'] = bf16_correction(p)
            state['error_bits_version'] = 2
        else:
            error_dtype = torch.int8 if error_bytes == 1 else torch.int16
            state['error_bits'] = torch.zeros_like(p, dtype=error_dtype)

    @staticmethod
    def get_param_fp32(p: torch.Tensor, state: dict[str, Any]) -> torch.Tensor:
        if state.get('error_bits_version') == 2:
            return get_bf16_master(p, state['error_bits'])
        return reconstruct_fp32_param(p, state['error_bits']) if 'error_bits' in state else p.to(torch.float32)

    @staticmethod
    def set_param_fp32(p: torch.Tensor, state: dict[str, Any], value: torch.Tensor, master_byte_width: int) -> None:
        if p.dtype == torch.bfloat16 and master_byte_width == 4:
            set_bf16_master(p, state['error_bits'], value)
            state['error_bits_version'] = 2
            return

        p.copy_(value.to(p.dtype))
        if 'error_bits' in state:
            state['error_bits'].copy_(compute_ecc_bits(value, p, master_byte_width))

    def _cache_param_stats(self, params: Iterable[torch.Tensor]) -> None:
        by_device = defaultdict(list)
        for p in params:
            if p.numel() == 0:
                self.param_absmax[id(p)] = 0.0
                continue
            by_device[p.device].append(p)

        for batch in by_device.values():
            maxima = [full_tensor(nonempty_shards(p.detach()).abs().max()) for p in batch]
            self.param_absmax.update(zip(map(id, batch), torch.stack(maxima).tolist()))

    def recompute_param_stats(self) -> None:
        self._cache_param_stats(p for group in self.param_groups for p in group['params'])

    def _step_foreach(
        self,
        group: ParamGroup,
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        state: dict[str, list[torch.Tensor]],
        bias_correction1: float | torch.Tensor,
        bias_correction2: float | torch.Tensor,
    ) -> None:
        beta1, beta2 = group['betas']

        if self.maximize:
            torch._foreach_neg_(grads)

        self.apply_weight_decay_foreach(params, grads, group['lr'], group['weight_decay'], True, False)

        torch._foreach_lerp_(state['exp_avg'], grads, weight=1.0 - beta1)
        torch._foreach_mul_(state['exp_avg_sq'], beta2)
        torch._foreach_addcmul_(state['exp_avg_sq'], grads, grads, value=1.0 - beta2)

        de_noms = torch._foreach_div(state['exp_avg_sq'], bias_correction2)
        torch._foreach_sqrt_(de_noms)
        torch._foreach_add_(de_noms, group['eps'])
        numerators = torch._foreach_div(state['exp_avg'], bias_correction1)
        foreach_addcdiv_(params, numerators, de_noms, value=-group['lr'])

    def _step_parameter(
        self,
        group: ParamGroup,
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        state: dict[str, Any],
        bias_correction1: float | torch.Tensor,
        bias_correction2: float | torch.Tensor,
    ) -> None:
        p = params[0]
        grad = grads[0].to(dtype=torch.float64 if p.dtype == torch.float64 else torch.float32)

        self.maximize_gradient(grad, maximize=self.maximize)

        exp_avg = materialize_state(state, 'exp_avg').to(dtype=grad.dtype)
        exp_avg_sq = materialize_state(state, 'exp_avg_sq').to(dtype=grad.dtype)
        param = p if p.dtype == torch.float64 else self.get_param_fp32(p, state)

        self.apply_weight_decay(param, grad, group['lr'], group['weight_decay'], True, False)

        beta1, beta2 = group['betas']
        exp_avg.lerp_(grad, weight=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

        denominator = exp_avg_sq.div(bias_correction2).sqrt_().add_(group['eps'])
        foreach_addcdiv_([param], [exp_avg.div(bias_correction1)], [denominator], value=-group['lr'])

        self.set_param_fp32(p, state, param, group['master_byte_width'])
        inplace = self._is_compiled(self._step_parameter) and p.dtype == torch.float32
        store_state(state, 'exp_avg', exp_avg, group['quantize'], p.dtype, inplace=inplace)
        store_state(state, 'exp_avg_sq', exp_avg_sq, group['quantize'], p.dtype, inplace=inplace)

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

            bias_correction1: float = self.debias(beta1, group['step'])
            bias_correction2: float = self.debias(beta2, group['step'])

            weight_decay = group['weight_decay']
            if group['decouple_lr'] and weight_decay > 0.0 and group['lr'] > 0.0:
                self.validate_positive(group['initial_lr'], 'initial_lr')
                weight_decay /= group['initial_lr']

            update_group = {**group, 'weight_decay': weight_decay}

            batched_params: set[torch.Tensor] = set()
            if (
                not group['quantize']
                and not group['decouple_lr']
                and self.can_use_foreach(group, group.get('foreach'))
            ):
                update_group = {
                    **group,
                    'params': [
                        p
                        for p in group['params']
                        if p.grad is not None
                        and p.dtype == torch.float32
                        and 'exp_avg' in self.state[p]
                        and 'exp_avg_sq' in self.state[p]
                        and self.state[p]['exp_avg'].dtype == torch.float32
                        and self.state[p]['exp_avg_sq'].dtype == torch.float32
                    ],
                }
                params, grads, state = self.collect_trainable_params(
                    update_group, self.state, ['exp_avg', 'exp_avg_sq']
                )
                batched_params.update(params)

                for batch in group_tensors_by_device_and_dtype(params, grads, state):
                    self._step_foreach(
                        group, batch['params'], batch['grads'], batch, bias_correction1, bias_correction2
                    )

            if self.check_numerics and group['lr'] != 0.0:
                self._cache_param_stats(
                    p for p in group['params']
                    if p.grad is not None and p.dtype != torch.float32 and id(p) not in self.param_absmax
                )

            for p in group['params']:
                if p.grad is None or p in batched_params:
                    continue

                self.maybe_check_numerics(p, group['lr'], group['master_byte_width'])
                update = (
                    self._get_step(self._step_parameter)
                    if p.dtype == torch.float32
                    else self._step_parameter
                )
                update(update_group, [p], [p.grad], self.state[p], bias_correction1, bias_correction2)

        return loss

    def state_dict(self) -> dict[str, Any]:
        state_dict = super().state_dict()
        if self.compress_state_dict:
            return state_dict

        state_dict['state'] = {param_id: dict(param_state) for param_id, param_state in state_dict['state'].items()}
        for param_state in state_dict['state'].values():
            for name in ('exp_avg', 'exp_avg_sq'):
                q_key, s_key = _quantized_key(name), _scales_key(name)
                if q_key not in param_state:
                    continue
                param_state[name] = dequantize_state(
                    param_state.pop(q_key), param_state.pop(s_key), *_state_spec(name)
                )

        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)

        for group in self.param_groups:
            group.setdefault('initial_lr', group['lr'])

        for group, saved_group in zip(self.param_groups, state_dict['param_groups']):
            for p, saved_id in zip(group['params'], saved_group['params']):
                state = self.state[p]
                if not state:
                    continue

                saved_state = state_dict['state'][saved_id]
                for key, value in saved_state.items():
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to(device=p.device)

                for name in ('exp_avg', 'exp_avg_sq'):
                    if group['quantize'] and name in state:
                        store_state(state, name, state.pop(name).to(torch.float32), True, p.dtype)
                    elif group['quantize'] and _quantized_key(name) in state:
                        signed, _, _ = _state_spec(name)
                        quantized_dtype = torch.int8 if signed else torch.uint8
                        state[_quantized_key(name)] = state[_quantized_key(name)].to(quantized_dtype)
                        state[_scales_key(name)] = state[_scales_key(name)].to(torch.float16)
                    elif not group['quantize'] and _quantized_key(name) in state:
                        state[name] = dequantize_state(
                            state.pop(_quantized_key(name)), state.pop(_scales_key(name)), *_state_spec(name)
                        ).to(dtype=p.dtype)

    def get_fp32_model_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        return {
            name: self.get_param_fp32(param.detach(), self.state.get(param, {})).detach().clone()
            for name, param in model.named_parameters()
        }

    @torch.no_grad()
    def set_fp32_model_state_dict(self, model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
        for name, param in model.named_parameters():
            if name not in state_dict:
                continue

            state = self.state[param]

            master_byte_width = next(
                group['master_byte_width']
                for group in self.param_groups
                if any(param is grouped_param for grouped_param in group['params'])
            )
            self._init_error_bits(param, state, master_byte_width)
            self.set_param_fp32(param, state, state_dict[name].to(torch.float32), master_byte_width)
