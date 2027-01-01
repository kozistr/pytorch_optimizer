import torch

from tests.fixtures import make_parameter
from tests.utils import build_optimizer


def test_ftrl_zero_lr(device):
    param = make_parameter(grad=1.0, device=device)
    optimizer = build_optimizer('ftrl', [param], lr=0.0)
    optimizer.step()

    torch.testing.assert_close(param, torch.zeros_like(param))
    assert not optimizer.state
