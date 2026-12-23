import pytest
import torch

from pytorch_optimizer.base.exception import NoClosureError
from tests.fixtures import make_parameter
from tests.utils import build_optimizer


def test_ssam_fisher_perturbation(device):
    p, q = [make_parameter((2,), device=device, grad=None) for _ in range(2)]
    q_weight = 2.0

    def fisher_closure():
        first, second = (p * p.new_tensor([5.0, 3.0])).unbind()
        yield first + second + q_weight * q.sum()
        yield -first + second
        yield p.new_zeros(())

    optimizer = build_optimizer(
        'ssam', [{'params': [p]}, {'params': [q]}], lr=0.1, rho=1.3, update_freq=2, fisher_closure=fisher_closure
    )

    for step in range(3):
        old_p, old_q = p.detach().clone(), q.detach().clone()
        p.grad = p.new_tensor([3.0, 4.0])
        q.grad = q.new_tensor([0.0, 12.0])

        def closure(old_p=old_p, old_q=old_q, step=step):
            torch.testing.assert_close(p, old_p + p.new_tensor([0.3, 0.4] if step < 2 else [0.0, 0.0]))
            torch.testing.assert_close(q, old_q + q.new_tensor([0.0, 0.0] if step < 2 else [0.0, 1.2]))
            p.grad = torch.full_like(p, 2.0)
            q.grad = torch.full_like(q, 3.0)
            return 1.0

        assert optimizer.step(closure) == 1.0
        torch.testing.assert_close(p, old_p - 0.2)
        torch.testing.assert_close(q, old_q - 0.3)
        q_weight = 10.0


def test_ssam_dynamic_mask(device):
    p, q = make_parameter((6,), device=device), make_parameter((2,), device=device)
    optimizer = build_optimizer('ssam', [p, q], lr=0.1, drop_rate=1.0, update_freq=2, total_steps=4)

    def perturb(p_grad, q_grad):
        p.grad, q.grad = p_grad, q_grad
        optimizer.first_step(zero_grad=True)
        mask = torch.cat([p.ne(0), q.ne(0)])
        optimizer.second_step(zero_grad=True)
        torch.testing.assert_close([p, q], [torch.zeros_like(p), torch.zeros_like(q)])
        return mask

    initial = perturb(torch.ones_like(p), torch.ones_like(q))
    assert initial.sum() == 4
    torch.testing.assert_close(perturb(torch.ones_like(p), torch.ones_like(q)), initial)

    scores = torch.arange(1.0, 7.0, device=device)
    perturb(scores, None)
    updated = perturb(torch.ones_like(p), torch.ones_like(q))
    drop = torch.cat([scores, torch.zeros_like(q)]).masked_fill(~initial, torch.inf).topk(2, largest=False).indices
    assert not updated[drop].any()
    assert updated.sum() == 4
    assert (updated & ~initial).sum() == 2
    torch.testing.assert_close(perturb(torch.ones_like(p), torch.ones_like(q)), updated)

    q.requires_grad_(False)
    assert perturb(torch.ones_like(p), None).sum() == 3


@pytest.mark.parametrize('sparsity', [0.0, 1.0])
def test_ssam_sparsity_endpoints(sparsity, device):
    p = make_parameter((2,), device=device)
    optimizer = build_optimizer('ssam', [p], lr=0.1, rho=0.5, sparsity=sparsity, perturb_eps=0.0)

    p.grad = p.new_tensor([3.0, 4.0])
    optimizer.first_step(zero_grad=True)
    torch.testing.assert_close(p, p.new_tensor([0.3, 0.4]) * (1.0 - sparsity))
    p.grad = torch.ones_like(p)
    optimizer.second_step(zero_grad=True)
    torch.testing.assert_close(p, torch.full_like(p, -0.1))

    p.grad = torch.zeros_like(p)
    optimizer.first_step(zero_grad=True)
    torch.testing.assert_close(p, torch.full_like(p, -0.1))
    optimizer.second_step(zero_grad=True)


def test_ssam_closure_failure(device):
    p = make_parameter((2,), device=device, grad=1.0)
    optimizer = build_optimizer('ssam', [p], lr=0.1, fisher_closure=lambda: iter(()))

    with pytest.raises(NoClosureError):
        optimizer.step()

    with pytest.raises(ValueError, match='per-sample loss'):
        optimizer.step(lambda: 0.0)

    optimizer.fisher_closure = None

    def closure():
        assert p.ne(0).sum() == 1
        raise RuntimeError('closure failed')

    with pytest.raises(RuntimeError, match='closure failed'):
        optimizer.step(closure)

    torch.testing.assert_close(p, torch.zeros_like(p))
