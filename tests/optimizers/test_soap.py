from copy import deepcopy

import pytest
import torch

from tests.fixtures import make_parameter
from tests.utils import build_optimizer


class TestSoap:
    def test_batched_momentum_refresh(self, device):
        params = [make_parameter((2, 3), device=device, dtype=torch.float64) for _ in range(2)]
        optimizer = build_optimizer('soap', params, foreach=True, precondition_frequency=2, betas=(0.5, 0.9))
        optimizer.step()
        grad = torch.arange(1, 7, device=device, dtype=torch.float64).reshape(2, 3)
        params[0].grad, params[1].grad = grad, grad.flip(0)
        optimizer.step()
        optimizer.step()

        checkpoint = deepcopy(optimizer.state_dict())
        checkpoint['param_groups'][0].pop('projected_momentum')
        checkpoint['param_groups'][0]['foreach'] = False
        for p, saved in zip(params, checkpoint['state'].values()):
            state = optimizer.state[p]
            saved['exp_avg'] = 0.75 * p.grad
            momentum = optimizer.project(state['exp_avg'], state, project_type='backward')
            torch.testing.assert_close(momentum, saved['exp_avg'])

        reference = [p.detach().clone().requires_grad_() for p in params]
        restored = build_optimizer('soap', reference)
        restored.load_state_dict(checkpoint)
        for p, ref in zip(params, reference):
            ref.grad = p.grad
        optimizer.step()
        restored.step()
        torch.testing.assert_close(params, reference)

    def test_rank_deficient_refresh(self, device):
        param = make_parameter((3, 1), device=device)
        param.grad[0] = 1.0
        optimizer = build_optimizer('soap', [param], precondition_frequency=1)
        optimizer.step()

        basis = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.6, -0.8], [0.0, 0.8, 0.6]], device=device)
        optimizer.state[param]['Q'][0].copy_(basis)
        optimizer.step()
        torch.testing.assert_close(optimizer.state[param]['Q'][0], basis)

    @pytest.mark.parametrize(
        'params',
        [
            {'merge_dims': True},
            {'merge_dims': True, 'precondition_1d': True, 'max_precondition_dim': 4, 'precondition_frequency': 1},
            {
                'merge_dims': True,
                'precondition_1d': False,
                'max_precondition_dim': 1,
                'precondition_frequency': 1,
                'normalize_gradient': True,
            },
        ],
    )
    def test_soap_parameters(self, params):
        parameters = [make_parameter(shape) for shape in ((8, 2), (8,), (1, 8))]
        parameters.append(make_parameter((1,), grad=None))
        optimizer = build_optimizer('soap', parameters, **params)
        optimizer.step()
        bases = [state['Q'] for state in optimizer.state.values()]
        optimizer.step()

        torch.testing.assert_close([state['Q'] for state in optimizer.state.values()], bases)
        torch.testing.assert_close(parameters, [torch.zeros_like(param) for param in parameters])

    def test_soap_merge_dims_channel_last(self):
        param = make_parameter((1, 1, 2, 2), grad=1.0)
        optimizer = build_optimizer(
            'soap',
            [param],
            merge_dims=True,
            precondition_1d=True,
            max_precondition_dim=2,
            precondition_frequency=1,
            data_format='channels_last',
        )

        for _ in range(2):
            optimizer.step()

        assert torch.isfinite(param).all()
