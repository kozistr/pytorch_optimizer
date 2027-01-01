import pytest
import torch

from tests.fixtures import make_parameter
from tests.utils import build_optimizer, sphere_loss


@pytest.mark.parametrize('optimizer_name', ['sophiah', 'adahessian'])
def test_hessian_optimizer(optimizer_name):
    param = make_parameter()

    optimizer = build_optimizer(optimizer_name, [param], hessian_distribution='gaussian', num_samples=2)

    (param.grad,) = torch.autograd.grad(sphere_loss(param), param, create_graph=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    sphere_loss(param).backward()
    optimizer.step(hessian=torch.zeros_like(param).unsqueeze(0))

    torch.testing.assert_close(optimizer.state[param]['hessian'], torch.zeros_like(param))


@pytest.mark.parametrize('external', [False, True])
def test_adahessian_late_gradient(external, device):
    active, late = [make_parameter(grad=None, device=device) for _ in range(2)]
    optimizer = build_optimizer('adahessian', [active, late], update_period=2, betas=(0.0, 0.0), lr=0.1)

    (active.grad,) = torch.autograd.grad(sphere_loss(active), active, create_graph=True)
    hessian = [torch.full_like(p, 2.0) for p in (active, late)] if external else None
    optimizer.step(hessian=hessian)

    loss = sphere_loss(active) + sphere_loss(late - 1.0)
    active.grad, late.grad = torch.autograd.grad(loss, (active, late), create_graph=not external)
    optimizer.step()

    torch.testing.assert_close(late, torch.full_like(late, 0.1))
