from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn.parallel import DistributedDataParallel

from pytorch_optimizer.optimizer.adamp import layer_cosine
from pytorch_optimizer.optimizer.utils.distributed import full_tensor
from pytorch_optimizer.optimizer.utils.gradient import clip_grad_norm
from tests.fixtures import TrainingModel, make_parameter
from tests.utils import build_optimizer, build_optimizer_parameters, make_closure
from tests.utils.distributed import distributed_runner

fsdp = pytest.importorskip('torch.distributed.fsdp')
dtensor = pytest.importorskip('torch.distributed.tensor')

pytestmark = [
    pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason='Gloo is unavailable'),
    pytest.mark.skipif(not hasattr(fsdp, 'fully_shard'), reason='FSDP2 is unavailable'),
]


@pytest.fixture(scope='module')
def distributed(tmp_path_factory):
    with distributed_runner() as run:
        def check(worker, *args):
            run(worker, tmp_path_factory.mktemp('gloo') / 'store', *args)

        yield check


def _mesh():
    return torch.distributed.device_mesh.init_device_mesh('cpu', (2,))


def _shard(mesh, tensor):
    return dtensor.distribute_tensor(tensor.detach(), mesh, [dtensor.Shard(0)]).requires_grad_()


def _wrap(model, backend, *, grouped=False):
    if backend == 'ddp':
        return DistributedDataParallel(model)

    mesh = _mesh()
    if grouped:
        fsdp.fully_shard(list(model), mesh=mesh)
    return fsdp.fully_shard(model, mesh=mesh)


def _train(name, model, batch):
    torch.manual_seed(123)
    options = {
        'lbfgs': {'max_iter': 2},
        'adashift': {'keep_num': 1, 'reduce_func': None},
        'kron': {'pre_conditioner_update_probability': 1.0},
        'klsoap': {'foreach': False},
    }
    fused = name in ('lomo', 'adalomo')
    params = model if fused else model.parameters()
    params, config = build_optimizer_parameters(params, name, {'lr': 0.01, **options.get(name, {})})
    if name == 'kron':
        np.random.seed(123)
        params = [{'params': []}, {'params': params}]
    optimizer = build_optimizer(name, params, **config)

    def closure():
        optimizer.zero_grad()
        # Average over samples only so SOAP gets identical initial gradients.
        loss = model(batch).square().sum() / batch.size(0)
        if not fused:
            loss.backward()
        return loss

    for _ in range(2):
        if name == 'lbfgs':
            optimizer.step(closure)
        elif fused:
            optimizer.fused_backward(closure(), lr=0.01)
        else:
            loss = closure()
            optimizer.step(make_closure(loss) if name in ('alig', 'emonavi') else None)


def _check_updates(rank, backend, name, output_features):
    inputs = torch.tensor([[1.0, -1.0], [0.5, 2.0], [-1.0, 2.0], [2.0, 1.0]])
    torch.manual_seed(42)
    reference = TrainingModel(output_features=output_features)
    with torch.no_grad():
        for param in reference.parameters():
            param.copy_((param * 8).round() / 8)

    model = _wrap(deepcopy(reference), backend)
    _train(name, model, inputs.chunk(2)[rank])
    _train(name, reference, inputs)
    for param, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(full_tensor(param), expected)


@pytest.mark.parametrize(
    ('backend', 'name', 'output_features'),
    [
        ('ddp', 'lomo', 3),
        ('ddp', 'adalomo', 3),
        ('ddp', 'alig', 3),
        ('ddp', 'emonavi', 3),
        ('fsdp2', 'adalomo', 3),
        ('fsdp2', 'adamp', 1),
        ('fsdp2', 'dadaptadam', 3),
        ('fsdp2', 'lbfgs', 3),
        ('fsdp2', 'sm3', 1),
        ('fsdp2', 'soap', 3),
        ('fsdp2', 'klsoap', 3),
        ('fsdp2', 'klshampoo', 3),
        ('fsdp2', 'kron', 3),
        ('fsdp2', 'adafactor', 1),
        ('fsdp2', 'adashift', 1),
    ],
)
def test_distributed_updates(distributed, backend, name, output_features):
    distributed(_check_updates, backend, name, output_features)


def _check_fisher_mask(rank, backend):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 1))
    torch.nn.init.eye_(model[0].weight)
    model = _wrap(model, backend, grouped=True)

    inputs = torch.tensor([[3.0, 2.0], [0.0, -4.0]]).chunk(2)
    param, bias = list(model.parameters())[-2:]
    param.grad = torch.ones_like(param)
    bias.grad = torch.full_like(bias, 5.0)
    optimizer = build_optimizer('ssam', [param], lr=0.1, fisher_closure=lambda: [model(inputs[rank]).sum()])
    optimizer.first_step()
    mask = optimizer.state[param]['mask']
    torch.testing.assert_close(full_tensor(mask), torch.tensor([[False, True]]))
    torch.testing.assert_close(param.grad, torch.ones_like(param))
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 5.0))
    optimizer.second_step()


@pytest.mark.parametrize('backend', ['ddp', 'fsdp2'])
def test_ssam_fisher_mask(distributed, backend):
    distributed(_check_fisher_mask, backend)


def _check_fp16_cosine(_rank):
    mesh = _mesh()
    # Squaring these values in FP16 overflows before the reduction.
    x = torch.full((3, 2), 256.0, dtype=torch.float16)
    y = torch.arange(6, dtype=torch.float16).reshape_as(x)
    expected = torch.nn.functional.cosine_similarity(x.float().flatten(), y.float().flatten(), dim=0)
    torch.testing.assert_close(layer_cosine(_shard(mesh, x), _shard(mesh, y)), expected)


def _check_complex_lbfgs(_rank):
    mesh = _mesh()
    sharded = _shard(mesh, torch.zeros(3, 2, dtype=torch.complex64))
    unused = _shard(mesh, torch.zeros(3))
    optimizer = build_optimizer('lbfgs', [sharded, unused], lr=0.1, max_iter=1)

    def complex_closure():
        sharded.grad = torch.full_like(sharded, 1 + 1j)
        return torch.tensor(1.0)

    optimizer.step(complex_closure)
    torch.testing.assert_close(sharded.full_tensor(), torch.full((3, 2), -(1 + 1j) * 0.1 / 12))
    torch.testing.assert_close(unused.full_tensor(), torch.zeros(3))


def _check_sara(_rank):
    mesh = _mesh()
    param = torch.eye(65, requires_grad=True)
    sharded = _shard(mesh, param)
    for p in (param, sharded):
        p.grad = torch.ones_like(p)
        optimizer = build_optimizer('sara', [p], lr=0.01, threshold=2.0, lambda_rank=0.1)
        optimizer.step()
    torch.testing.assert_close(sharded.full_tensor(), param)


def _check_gradient_clipping(_rank):
    param = make_parameter((3, 2), grad=1.0)
    sharded = _shard(_mesh(), param)
    sharded.grad = torch.ones_like(sharded)
    norm = 6 ** 0.5
    torch.testing.assert_close(clip_grad_norm([sharded], sync=True), torch.tensor(norm))
    torch.testing.assert_close(clip_grad_norm([param], sync=True), torch.tensor(norm * 2**0.5))
    mixed = clip_grad_norm([param, sharded], max_norm=norm, sync=True)
    torch.testing.assert_close(mixed, torch.tensor(norm * 3**0.5))
    torch.testing.assert_close(sharded.grad.full_tensor(), torch.full_like(param, 1.0 / 3**0.5))


@pytest.mark.parametrize(
    'check',
    [
        pytest.param(_check_fp16_cosine, id='fp16_cosine'),
        pytest.param(_check_complex_lbfgs, id='complex_lbfgs'),
        pytest.param(_check_sara, id='sara'),
        pytest.param(_check_gradient_clipping, id='mixed_gradient_clipping'),
    ],
)
def test_sharded_parameters(distributed, check):
    distributed(check)


def _check_hessian(rank, name):
    param = make_parameter((3, 2), grad=None)
    inactive = make_parameter((3, 2), grad=None)
    optimizer = build_optimizer(name, [param, inactive], update_period=2, hessian_distribution='rademacher')
    for _ in range(2):
        expected_grad = 2 * param.detach() - 1
        loss = (param - rank).square().sum()
        (param.grad,) = torch.autograd.grad(loss, param, create_graph=True)
        optimizer.step()
        torch.testing.assert_close(param.grad, expected_grad)
        torch.testing.assert_close(optimizer.state[param]['hessian'], torch.full_like(param, 2.0))
    assert inactive.grad is None
    torch.testing.assert_close(inactive, torch.zeros_like(inactive))

    sharded = _shard(_mesh(), param)
    sharded.grad = torch.ones_like(sharded)
    optimizer = build_optimizer(name, [sharded])
    optimizer.step(hessian=[torch.full_like(param, 2.0)])
    torch.testing.assert_close(optimizer.state[sharded]['hessian'].full_tensor(), torch.full_like(param, 2.0))


@pytest.mark.parametrize('name', ['adahessian', 'sophiah'])
def test_distributed_hessian(distributed, name):
    distributed(_check_hessian, name)
