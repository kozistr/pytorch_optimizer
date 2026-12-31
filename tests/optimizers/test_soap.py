from copy import deepcopy

import pytest
import torch

from tests.fixtures import make_parameter
from tests.utils import build_optimizer


class TestSoap:
    def test_batched_momentum_refresh(self, device):
        params = [make_parameter((2, 3), dtype=torch.float64, device=device) for _ in range(2)]
        reference = [p.detach().clone().requires_grad_() for p in params]
        options = {'precondition_frequency': 2, 'normalize_gradient': True, 'betas': (0.7, 0.9)}
        batched = build_optimizer('soap', params, foreach=True, **options)
        single = build_optimizer('soap', reference, foreach=False, **options)
        momentum = [torch.zeros_like(p) for p in params]
        for step in range(5):
            for i, (p, ref) in enumerate(zip(params, reference)):
                grad = torch.arange(6, device=device, dtype=p.dtype).reshape_as(p).roll(step + i, dims=1)
                p.grad = ref.grad = grad - (step + 1)
                if step:
                    momentum[i].lerp_(p.grad, 0.3)

            batched.step()
            single.step()
            torch.testing.assert_close(params, reference)
            for p, expected in zip(params, momentum):
                state = batched.state[p]
                torch.testing.assert_close(batched.project(state['exp_avg'], state, project_type='backward'), expected)

        checkpoint = deepcopy(batched.state_dict())
        checkpoint['param_groups'][0].pop('projected_momentum')
        for state, expected in zip(checkpoint['state'].values(), momentum):
            state['exp_avg'] = expected
        single.load_state_dict(checkpoint)
        batched.step()
        single.step()
        torch.testing.assert_close(params, reference)

    def test_zero_gram_refresh(self):
        p = make_parameter((2, 3))
        optimizer = build_optimizer('soap', [p], precondition_frequency=1)
        optimizer.step()
        initial = optimizer.state[p]['Q']
        optimizer.step()
        torch.testing.assert_close(optimizer.state[p]['Q'], initial)

    def test_bf16_master_weights(self):
        params = [make_parameter((2, 2), dtype=torch.bfloat16) for _ in range(2)]
        with pytest.raises(ValueError, match='master_weight_bits'):
            build_optimizer('soap', params, master_weight_bits=24)

        optimizer = build_optimizer('soap', params, master_weight_bits=32, foreach=True, lr=1e-3, weight_decay=0.0)
        with torch.no_grad():
            for p in params:
                p.fill_(1.0)
                p.grad = torch.eye(2, dtype=p.dtype)
        for _ in range(3):
            optimizer.step()
        expected = (1.0 - 0.002 * torch.eye(2)).bfloat16()
        torch.testing.assert_close(params, [expected, expected], atol=0, rtol=0)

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
        for _ in range(2):
            optimizer.step()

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
