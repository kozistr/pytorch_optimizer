import torch
from torch import nn

from pytorch_optimizer.optimizer.utils.matrix import DTensor, has_dtensor

if has_dtensor:
    try:
        from torch.distributed.tensor import _utils as dtensor_utils
    except ImportError:  # pragma: no cover
        from torch.distributed._tensor import _utils as dtensor_utils  # type: ignore


def has_overflow(grad_norm: torch.Tensor) -> bool:
    """Return whether a tensor contains NaN or infinite values."""
    return bool(torch.logical_or(torch.isnan(grad_norm), torch.isinf(grad_norm)).any())


def to_real(x: torch.Tensor) -> torch.Tensor:
    """Return the real part of a complex tensor, or the original real tensor."""
    return x.real if torch.is_complex(x) else x


def bf16_correction(param: torch.Tensor) -> torch.Tensor:
    """Allocate two residual bytes per weight, using a collective-safe dtype for shards."""
    if has_dtensor and isinstance(param, DTensor):
        low = torch.zeros_like(param, dtype=torch.uint8)
        return low.unsqueeze(-1).expand(*param.shape, 2).contiguous()
    return torch.zeros_like(param, dtype=torch.int16)


def get_bf16_master(param: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
    """Restore an FP32 weight from a rounded BF16 value and its signed low word."""
    sharded = has_dtensor and isinstance(param, DTensor)
    high = param.to_local() if sharded else param
    low = correction.to_local().view(torch.int16).squeeze(-1) if sharded else correction
    bits = (high.view(torch.int16).int() << 16) + low.int()
    value = bits.view(torch.float32)
    if sharded:
        return DTensor.from_local(
            value, param.device_mesh, param.placements, shape=param.shape, stride=param.stride()
        )
    return value


def set_bf16_master(param: torch.Tensor, correction: torch.Tensor, value: torch.Tensor) -> None:
    """Round the high word and keep the signed residual, including ties and exponent crossings."""
    if has_dtensor and isinstance(param, DTensor):
        param, value = param.to_local(), value.to_local()
        correction = correction.to_local().view(torch.int16).squeeze(-1)

    bits = value.view(torch.int32)
    high = ((bits + 0x8000) >> 16).to(torch.int16)
    param.copy_(high.view(torch.bfloat16))
    correction.copy_(bits.to(torch.int16))


def master_weight(param: torch.Tensor, state: dict, group: dict) -> torch.Tensor:
    """Materialize an opt-in BF16 master weight for the duration of an update."""
    if group.get('master_weight_bits') != 32 or param.dtype != torch.bfloat16:
        return param

    if 'error_bits' not in state:
        state['error_bits'] = bf16_correction(param)
    return get_bf16_master(param, state['error_bits'])


def store_master_weight(param: torch.Tensor, state: dict, value: torch.Tensor) -> None:
    """Write back the FP32 master only when the update used a separate buffer."""
    if value is not param:
        set_bf16_master(param, state['error_bits'], value)


@torch.no_grad()
def copy_stochastic(target: torch.Tensor, source: torch.Tensor, *, step: int | None = None, offset: int = 0) -> None:
    """Copy float32 values to bfloat16 with stochastic rounding.

    reference: https://github.com/pytorch/pytorch/issues/120376#issuecomment-1974828905

    Args:
        target: A tensor in bfloat16 format to copy to.
        source: A tensor in float32 format to copy from.
        step: Use deterministic rounding for this step. `None` uses the PyTorch random generator.
        offset: Flat index of the first element for a contiguous shard.

    """
    if has_dtensor and isinstance(source, DTensor):
        if step is not None:
            layout = (source.shape, source.device_mesh, source.placements)
            if hasattr(dtensor_utils, 'compute_local_shape_and_global_offset'):
                shape, starts = dtensor_utils.compute_local_shape_and_global_offset(*layout)
            else:  # pragma: no cover
                shape, starts = source.to_local().shape, dtensor_utils.compute_local_offset(*layout)
            index = torch.zeros(shape, dtype=torch.int64, device=source.device)
            for axis, (start, size) in enumerate(zip(starts, shape)):
                coords = torch.arange(start, start + size, device=source.device)
                index.mul_(source.shape[axis]).add_(coords.view([-1] + [1] * (source.ndim - axis - 1)))
        target, source = target.to_local(), source.to_local()
    elif step is not None:
        index = torch.arange(source.numel(), device=source.device, dtype=torch.int64).reshape(source.shape)

    if step is None:
        result = torch.randint_like(source, dtype=torch.int32, low=0, high=1 << 16)
    else:
        index.add_(offset + step * 0x9E3779B9)
        index = (index ^ (index >> 16)) * 0x45D9F3B
        index = (index ^ (index >> 16)) * 0x45D9F3B
        result = (index ^ (index >> 16)).int().bitwise_and_(0xFFFF)

    result.add_(source.view(dtype=torch.int32))

    result.bitwise_and_(-65536)

    target.copy_(result.view(dtype=torch.float32))


class StochasticAccumulator:
    """Accumulate bfloat16 gradients with stochastic rounding.

    Attach hooks once, then restore the accumulated gradient buffers before each optimizer step.

    Examples:
        ```python
        hooks = StochasticAccumulator.assign_hooks(model)
        optimizer.zero_grad()
        for inputs, targets in microbatches:
            loss = loss_fn(model(inputs), targets) / len(microbatches)
            loss.backward()
        StochasticAccumulator.reassign_grad_buffer(model)
        optimizer.step()
        optimizer.zero_grad()
        ```

    """

    @staticmethod
    def stochastic_grad_accum(p: torch.Tensor) -> None:
        if hasattr(p, 'acc_grad'):
            acc_grad_fp32 = p.acc_grad.to(torch.float32, copy=True)
            acc_grad_fp32.add_(p.grad.to(torch.float32))

            copy_stochastic(p.acc_grad, acc_grad_fp32)
        else:
            p.acc_grad = p.grad.to(torch.bfloat16, copy=True)  # ty: ignore[invalid-assignment]

        del p.grad

    @staticmethod
    def reassign_grad_buffer(model: nn.Module) -> None:
        for _, p in model.named_parameters():
            if p.requires_grad and hasattr(p, 'acc_grad'):
                p.grad = p.acc_grad  # ty: ignore[invalid-assignment]
                del p.acc_grad

    @staticmethod
    def assign_hooks(model: nn.Module) -> list:
        return [
            p.register_post_accumulate_grad_hook(StochasticAccumulator.stochastic_grad_accum)
            for _, p in model.named_parameters()
            if p.requires_grad
        ]
