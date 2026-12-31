import pytest
import torch

from pytorch_optimizer import FAdam


@pytest.mark.parametrize('foreach', [False, True])
def test_float64_parameters_with_default_momentum_dtype(foreach):
    param = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
    param.grad = torch.ones_like(param)
    expected = torch.nn.Parameter(torch.ones(3, dtype=torch.float32))
    expected.grad = torch.ones_like(expected)

    FAdam([param], lr=1e-3, foreach=foreach).step()
    FAdam([expected], lr=1e-3, foreach=foreach).step()

    torch.testing.assert_close(param.detach().float(), expected.detach())
