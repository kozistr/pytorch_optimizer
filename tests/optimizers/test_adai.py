import pytest
import torch

from pytorch_optimizer import Adai


@pytest.mark.parametrize('foreach', [False, True])
def test_bfloat16_step_stays_finite(foreach, monkeypatch):
    param = torch.nn.Parameter(torch.tensor([1.0, 1.0], dtype=torch.bfloat16))
    param.grad = torch.tensor([0.01, 1.0], dtype=torch.bfloat16)

    opt = Adai([param], lr=1e-2, foreach=foreach)
    called_foreach = False
    orig_foreach = opt._step_foreach

    def spy_foreach(*args, **kwargs):
        nonlocal called_foreach
        called_foreach = True
        return orig_foreach(*args, **kwargs)

    monkeypatch.setattr(opt, '_step_foreach', spy_foreach)
    opt.step()

    assert called_foreach is foreach
    assert torch.isfinite(param).all()
    assert (1.0 - opt.state[param]['beta1_prod'] > 0).all()


@pytest.mark.parametrize('order', [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)])
def test_mixed_dtype_group_matches_per_tensor(order):
    p0_ref = torch.nn.Parameter(torch.tensor([1.0, 1.0], dtype=order[0]))
    p1_ref = torch.nn.Parameter(torch.tensor([1.0, 1.0], dtype=order[1]))
    p0_ref.grad = torch.tensor([0.01, 1.0], dtype=order[0])
    p1_ref.grad = torch.tensor([0.01, 1.0], dtype=order[1])

    p0_fe = torch.nn.Parameter(p0_ref.detach().clone())
    p1_fe = torch.nn.Parameter(p1_ref.detach().clone())
    p0_fe.grad = p0_ref.grad.clone()
    p1_fe.grad = p1_ref.grad.clone()

    Adai([p0_ref, p1_ref], lr=1e-2, foreach=False).step()
    Adai([p0_fe, p1_fe], lr=1e-2, foreach=True).step()

    assert torch.isfinite(p0_fe).all() and torch.isfinite(p1_fe).all()
    torch.testing.assert_close(p0_fe, p0_ref)
    torch.testing.assert_close(p1_fe, p1_ref)
