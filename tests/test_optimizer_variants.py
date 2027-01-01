from typing import Any

import pytest
import torch

from pytorch_optimizer import KLShampoo, Magma, load_optimizer
from tests.fixtures import build_model
from tests.optimizer_cases import (
    FOREACH_OPTIMIZERS,
    GRADIENT_OPTIONS,
    MAXIMIZE_OPTIMIZERS,
    SKIP_CAPABILITY_PROBE,
    optimizers_with_argument,
)
from tests.utils import Trainer, build_optimizer, build_optimizer_parameters, ids


@pytest.mark.parametrize('optimizer_name', sorted(optimizers_with_argument('master_weight_bits')))
def test_bf16_master_weight(optimizer_name, device):
    params = [torch.ones(1, 1, dtype=torch.bfloat16, device=device, requires_grad=True) for _ in range(2)]
    for p in params:
        p.grad = torch.ones_like(p)

    options = {'lr': 1e-3, 'weight_decay': 0.0, 'foreach': True}
    if optimizer_name == 'muon':
        options.update(use_muon=True, foreach=False, ns_steps=1, ns_coeffs=(1.0, 0.0, 0.0))

    optimizer = build_optimizer(optimizer_name, params, master_weight_bits=32, **options)
    if optimizer_name == 'soap':
        optimizer.step()
    optimizer.step()
    optimizer.step()
    torch.testing.assert_close(params, [torch.full_like(p, 0.998) for p in params], atol=0, rtol=0)

    if optimizer_name != 'flashadamw':
        with pytest.raises(ValueError, match='master_weight_bits'):
            build_optimizer(optimizer_name, params, master_weight_bits=24, **options)


@pytest.mark.parametrize(
    ('optimizer_name', 'options', 'foreach'),
    [
        (name, options, foreach)
        for name, options in (
            ('adalite', {}),
            ('adamp', {}),
            ('adamwsn', {'sn': True}),
            ('apollo', {}),
            ('grams', {}),
            ('kron', {'pre_conditioner_update_probability': 0.0, 'balance_prob': 0.0}),
            ('lamb', {'rectify': True, 'degenerated_to_sgd': True}),
            ('laprop', {}),
            ('mars', {}),
            ('prodigy', {'d0': 0.1}),
            ('radam', {'degenerated_to_sgd': True}),
            ('ranger21', {'num_iterations': 10, 'centralize_gradients': False, 'normalize_gradients': False}),
            ('sgdp', {}),
            ('sgdsai', {}),
            ('tam', {}),
        )
        for foreach in ([False, True] if name in FOREACH_OPTIMIZERS else [False])
    ],
)
def test_coupled_weight_decay(optimizer_name, options, foreach, device):
    shape = (2, 3, 2) if optimizer_name == 'adalite' else (2, 2)
    params = [torch.ones(shape, requires_grad=True, device=device) for _ in range(2)]
    config = {**options, 'lr': 0.1, 'weight_decouple': False}

    if optimizer_name in FOREACH_OPTIMIZERS:
        config['foreach'] = foreach

    optimizers = [
        build_optimizer(optimizer_name, [p], **config, weight_decay=decay)
        for p, decay in zip(params, (0.1, 0.0))
    ]
    params[0].grad = torch.full_like(params[0], -0.05)
    params[1].grad = params[0].grad + 0.1 * params[1].detach()

    for optimizer in optimizers:
        optimizer.step()

    torch.testing.assert_close(params[0], params[1])


def test_ftrl_learning_rate_power(device):
    param = torch.ones(1, requires_grad=True, device=device)
    optimizer = build_optimizer('ftrl', [param], lr=0.1, lr_power=-1.0)
    param.grad = torch.full_like(param, 2.0)
    optimizer.step()
    torch.testing.assert_close(param, torch.full_like(param, 0.95))

    optimizer.param_groups[0]['lr'] = 0.0
    optimizer.step()
    torch.testing.assert_close(param, torch.full_like(param, 0.95))


ADANORM_SUPPORTED_OPTIMIZERS: list[tuple[str, dict[str, Any], int]] = [
    ('adabelief', {'lr': 5e-1, 'weight_decay': 1e-3}, 10),
    ('adamp', {'lr': 5e-1, 'weight_decay': 1e-3}, 5),
    ('adams', {'lr': 7.5e-1, 'weight_decay': 1e-3}, 5),
    ('adapnm', {'lr': 5e-1, 'weight_decay': 1e-3}, 5),
    ('diffgrad', {'lr': 5e-1, 'weight_decay': 1e-3}, 5),
    ('lamb', {'lr': 5e-2}, 10),
    ('radam', {'lr': 5e0, 'weight_decay': 1e-3}, 10),
    ('ranger', {'lr': 2.5e0, 'weight_decay': 1e-3}, 75),
    ('adan', {'lr': 5e-1, 'weight_decay': 1e-3}, 5),
    ('lion', {'lr': 5e-1, 'weight_decay': 1e-3}, 5),
    ('adamax', {'lr': 5e-1, 'weight_decay': 1e-3}, 5),
    ('aida', {'lr': 1e0, 'weight_decay': 1e-3}, 5),
]

ADAMD_SUPPORTED_OPTIMIZERS: list[tuple[str, dict[str, Any], int]] = [
    ('adabelief', {'lr': 1e1, 'weight_decay': 1e-3}, 5),
    ('adabound', {'lr': 1e0, 'gamma': 0.1, 'weight_decay': 1e-3}, 35),
    ('adamp', {'lr': 1e0, 'weight_decay': 1e-3}, 5),
    ('adams', {'lr': 2e0, 'weight_decay': 1e-3}, 5),
    ('diffgrad', {'lr': 2e0, 'weight_decay': 1e-3, 'rectify': True}, 15),
    ('diffgrad', {'lr': 2e0, 'weight_decay': 1e-3}, 5),
    ('lamb', {'lr': 1e0, 'weight_decay': 1e-3, 'rectify': True}, 30),
    ('radam', {'lr': 1e0, 'weight_decay': 1e-3}, 25),
    ('ranger', {'lr': 5e0, 'weight_decay': 1e-3}, 50),
    ('ranger21', {'lr': 5e-1, 'weight_decay': 1e-3, 'num_iterations': 125, 'disable_lr_scheduler': True}, 125),
    ('adapnm', {'lr': 1e0, 'weight_decay': 1e-3}, 10),
    ('novograd', {'lr': 1e0, 'weight_decay': 1e-3}, 5),
    ('adanorm', {'lr': 1e0, 'weight_decay': 1e-3}, 5),
    ('yogi', {'lr': 1e0, 'weight_decay': 1e-3}, 5),
    ('adamod', {'lr': 1e2, 'weight_decay': 1e-3}, 20),
    ('adamax', {'lr': 1e0, 'weight_decay': 1e-3}, 5),
    ('avagrad', {'lr': 1e1, 'weight_decay': 1e-3}, 5),
    ('adahessian', {'lr': 5e0, 'weight_decay': 1e-3}, 5),
    ('aida', {'lr': 1e1, 'weight_decay': 1e-3, 'rectify': True}, 10),
    ('aida', {'lr': 1e1, 'weight_decay': 1e-3, 'rectify': True, 'foreach': False}, 10),
]

COPT_SUPPORTED_OPTIMIZERS: list[tuple[str, dict[str, Any], int]] = [
    ('adafactor', {'lr': 1e0, 'weight_decay': 1e-3, 'scale_parameter': False, 'relative_step': False}, 5),
    ('lion', {'lr': 5e-1, 'weight_decay': 1e-3}, 5),
    ('ademamix', {'lr': 1e0}, 2),
    ('laprop', {'lr': 1e0}, 2),
    ('adamp', {'lr': 5e-1, 'nesterov': True}, 5),
    ('adamp', {'lr': 5e-1, 'nesterov': True, 'foreach': True, 'weight_decay': 1e-3, 'weight_decouple': False}, 5),
    ('adopt', {'lr': 1e1}, 3),
    ('adashift', {'lr': 1e0, 'keep_num': 1}, 5),
    ('adashift', {'lr': 1e0, 'keep_num': 1, 'foreach': False}, 5),
    ('mars', {'lr': 5e-1, 'lr_1d': 5e-1, 'weight_decay': 1e-3, 'foreach': False}, 3),
    ('mars', {'lr': 5e-1, 'lr_1d': 5e-1, 'weight_decay': 1e-3, 'optimize_1d': True}, 3),
    (
        'muon',
        {
            'lr': 5e-1,
            'weight_decay': 1e-3,
            'use_adjusted_lr': True,
            'adamw_lr': 5e-1,
            'adamw_betas': (0.9, 0.98),
            'adamw_wd': 1e-2,
            'foreach': True,
        },
        7,
    ),
    (
        'adago',
        {
            'lr': 5e-1,
            'use_adjusted_lr': True,
            'adamw_lr': 5e-1,
            'adamw_betas': (0.9, 0.98),
            'adamw_wd': 1e-2,
            'foreach': True,
        },
        7,
    ),
]

STABLE_ADAMW_SUPPORTED_OPTIMIZERS: list[tuple[str, dict[str, Any], int]] = [
    ('adopt', {'lr': 1e0, 'weight_decay': 1e-3, 'stable_adamw': True}, 5),
    ('ademamix', {'lr': 1e0, 'weight_decay': 1e-3, 'stable_adamw': True}, 10),
]


class TestMaximize:
    @pytest.mark.parametrize(
        ('optimizer_name', 'foreach', 'wrap_magma'),
        [
            (name, foreach, False)
            for name in sorted(MAXIMIZE_OPTIMIZERS)
            if name not in SKIP_CAPABILITY_PROBE
            for foreach in ([False, True] if name in FOREACH_OPTIMIZERS else [False])
        ]
        + [
            pytest.param('adamw', False, True, id='magma-adamw'),
            pytest.param('adamp', False, True, id='magma-adamp'),
        ],
    )
    def test_maximize(self, optimizer_name, foreach, wrap_magma, device):
        shape = (2, 2, 1) if optimizer_name == 'splus' else (2, 2)
        dtype = torch.float64 if optimizer_name == 'fadam' else torch.float32
        shapes = [shape]
        options = GRADIENT_OPTIONS.get(optimizer_name, {}).copy()
        iterations = 2 if optimizer_name in ('adan', 'dadaptadan') else 1

        if issubclass(load_optimizer(optimizer_name), KLShampoo):
            shapes.extend([shape, ()])
            options.update(shampoo_beta=0.5, max_preconditioner_value=None)
            iterations = 2

        if optimizer_name == 'adagc':
            options['warmup_steps'] = 2
            iterations = 2

        if optimizer_name == 'dadaptadan':
            options['d0'] = 1e-3

        if optimizer_name in FOREACH_OPTIMIZERS:
            options['foreach'] = foreach

        if optimizer_name == 'kron':
            options.update(pre_conditioner_update_probability=1.0, balance_prob=0.0)

        if wrap_magma:
            options['lr'] = 0.1

        params = [
            [torch.full(shape, 2.0, requires_grad=True, device=device, dtype=dtype) for shape in shapes]
            for _ in range(2)
        ]
        for side, maximize in zip(params, (True, False)):
            optimizer = build_optimizer(optimizer_name, side, maximize=maximize, **options)
            if wrap_magma:
                optimizer = Magma(optimizer, mask_prob=1.0)
            if optimizer_name.startswith('schedulefree'):
                optimizer.train()

            step_options = {}
            if optimizer_name in ('adahessian', 'sophiah'):
                step_options['hessian'] = [torch.ones_like(side[0])]

            with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
                torch.manual_seed(42)

                for _ in range(iterations):
                    for param in side:
                        param.grad = torch.full_like(param, 0.5 if maximize else -0.5)

                    optimizer.step(lambda: 0.1, **step_options)

        torch.testing.assert_close(params[0], params[1])


@pytest.mark.parametrize(
    ('optimizer_config', 'options', 'threshold'),
    [
        pytest.param(recipe, options, threshold, id=f'{variant}-{ids(recipe)}')
        for variant, recipes, options, threshold in (
            ('adanorm', ADANORM_SUPPORTED_OPTIMIZERS, {'adanorm': True}, 1.75),
            ('adam_debias', ADAMD_SUPPORTED_OPTIMIZERS, {'adam_debias': True}, 2.0),
            ('cautious', COPT_SUPPORTED_OPTIMIZERS, {'cautious': True}, 1.5),
            ('stable_adamw', STABLE_ADAMW_SUPPORTED_OPTIMIZERS, {}, 1.5),
        )
        for recipe in recipes
    ],
)
def test_variant_training(optimizer_config, options, threshold, environment):
    optimizer_name, config, iterations = optimizer_config
    x_data, y_data = environment
    model, loss_fn = build_model(device=x_data.device)
    parameters, config = build_optimizer_parameters(model.parameters(), optimizer_name, config)
    optimizer = build_optimizer(optimizer_name, parameters, **config, **options)

    trainer = Trainer(model, loss_fn, optimizer, x_data, y_data)
    trainer.run(iterations=iterations, create_graph=optimizer_name == 'adahessian', threshold=threshold)
