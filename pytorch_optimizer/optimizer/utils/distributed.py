import torch
import torch.distributed as dist

from pytorch_optimizer.base.type import ParamGroup
from pytorch_optimizer.optimizer.utils.matrix import DTensor, has_dtensor

if has_dtensor:
    from pytorch_optimizer.optimizer.utils.matrix import Replicate


def full_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Resolve a sharded tensor or partial reduction to a regular tensor."""
    return tensor.full_tensor() if has_dtensor and isinstance(tensor, DTensor) else tensor


def local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return a view of the local shard for elementwise masked updates."""
    return tensor.to_local() if has_dtensor and isinstance(tensor, DTensor) else tensor


def nonempty_shards(tensor: torch.Tensor) -> torch.Tensor:
    """Replicate small tensors before reductions that require at least one local element."""
    if has_dtensor and isinstance(tensor, DTensor) and tensor.ndim and tensor.size(0) < tensor.device_mesh.size():
        return tensor.redistribute(placements=[Replicate()] * tensor.device_mesh.ndim)
    return tensor


def inner_product(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Reduce over all elements without flattening uneven shards."""
    if has_dtensor and isinstance(x, DTensor):
        return (x * y).sum().full_tensor()
    return torch.dot(x.flatten(), y.flatten())


def reduced(tensor: torch.Tensor) -> torch.Tensor:
    """Reduce partial placements and preserve any remaining shard dimensions."""
    if has_dtensor and isinstance(tensor, DTensor) and any(p.is_partial() for p in tensor.placements):
        placements = [Replicate() if p.is_partial() else p for p in tensor.placements]
        return tensor.redistribute(placements=placements)
    return tensor


def shard_like(tensor: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """Distribute a full tensor using the parameter's mesh and placements."""
    if has_dtensor and isinstance(param, DTensor):
        if not isinstance(tensor, DTensor):
            tensor = DTensor.from_local(tensor, device_mesh=param.device_mesh)
        if tensor.placements != param.placements:
            return tensor.redistribute(placements=param.placements)
    return tensor


def shared_random(tensor: torch.Tensor) -> torch.Tensor:
    """Use the same optimizer randomness across data-parallel ranks."""
    if dist.is_initialized():
        dist.broadcast(tensor, src=0)
    return tensor


def mean_loss(loss: float | torch.Tensor, param_groups: list[ParamGroup]) -> float | torch.Tensor:
    """Average the scalar objective used to choose a distributed update."""
    if not dist.is_initialized():
        return loss
    device = next((p.device for group in param_groups for p in group['params']), None)
    value = torch.as_tensor(loss, device=device).detach().clone()
    dist.all_reduce(value)
    return value / dist.get_world_size()
