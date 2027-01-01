from copy import deepcopy

import torch

from tests.fixtures import make_parameter
from tests.utils import build_optimizer


def test_adabound_zero_lr(device):
    param = make_parameter(grad=1.0, device=device)
    optimizer = build_optimizer('adabound', [param], lr=0.0)
    optimizer.param_groups[0]['lr'] = 1e-3
    optimizer.step()

    assert optimizer.base_lrs == [1e-3]

    second = make_parameter(grad=1.0, device=device)
    optimizer.add_param_group({'params': [second], 'lr': 0.1, 'gamma': 1.0, 'final_lr': 0.01})
    optimizer.step()
    optimizer.param_groups[1]['lr'] = 0.01

    restored_params = [p.detach().clone().requires_grad_() for p in (param, second)]
    restored = build_optimizer('adabound', [{'params': [p]} for p in restored_params], lr=0.01)
    restored.load_state_dict(deepcopy(optimizer.state_dict()))
    for p in restored_params:
        p.grad = torch.ones_like(p)

    optimizer.step()
    restored.step()
    torch.testing.assert_close(restored_params, [param, second], atol=0, rtol=0)
