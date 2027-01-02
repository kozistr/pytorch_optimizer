from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn.parallel import DistributedDataParallel

from pytorch_optimizer.optimizer.utils.distributed import layer_cosine
from pytorch_optimizer.optimizer.utils.gradient import clip_grad_norm
from tests.fixtures import TrainingModel, make_parameter
from tests.utils import build_optimizer, build_optimizer_parameters
from tests.utils.distributed import run_distributed

fsdp = pytest.importorskip('torch.distributed.fsdp')
dtensor = pytest.importorskip('torch.distributed.tensor')


def _check_distributed_updates(rank):
    mesh = torch.distributed.device_mesh.init_device_mesh('cpu', (2,))
    inputs = torch.tensor([[1.0, -1.0], [0.5, 2.0], [-1.0, 2.0], [2.0, 1.0]])

    def train(name, model, batch):
        params = model if name in ('lomo', 'adalomo') else model.parameters()
        params, options = build_optimizer_parameters(params, name, {'lr': 0.01})
        if name == 'lbfgs':
            options['max_iter'] = 2
        if name == 'adashift':
            options.update(keep_num=1, reduce_func=None)
        if name == 'kron':
            options['pre_conditioner_update_probability'] = 1.0
            params = [{'params': []}, {'params': params}]
            np.random.seed(123)
        if name == 'klsoap':
            options['foreach'] = False
        optimizer = build_optimizer(name, params, **options)

        def closure():
            optimizer.zero_grad()
            # Average over samples only so both reductions give SOAP identical initial gradients.
            loss = model(batch).square().sum() / batch.size(0)
            if name not in ('lomo', 'adalomo'):
                loss.backward()
            return loss

        for _ in range(2):
            if name == 'lbfgs':
                optimizer.step(closure)
            elif name in ('lomo', 'adalomo'):
                optimizer.fused_backward(closure(), lr=0.01)
            elif name in ('alig', 'emonavi'):
                optimizer.step(closure().item)
            else:
                closure()
                optimizer.step()

    ddp_names = ('lomo', 'adalomo', 'alig', 'emonavi')
    fsdp_names = (
        'adalomo', 'adamp', 'dadaptadam', 'lbfgs', 'sm3', 'soap', 'klsoap', 'klshampoo',
        'kron', 'adafactor', 'adashift',
    )
    for name, ddp in [(name, True) for name in ddp_names] + [(name, False) for name in fsdp_names]:
        torch.manual_seed(42)
        reference = TrainingModel(output_features=1 if name in ('adafactor', 'adamp', 'adashift', 'sm3') else 3)
        with torch.no_grad():
            for param in reference.parameters():
                param.copy_((param * 8).round() / 8)
        model = deepcopy(reference)
        if ddp:
            model = DistributedDataParallel(model)
        else:
            fsdp.fully_shard(model, mesh=mesh)
        torch.manual_seed(123)
        train(name, model, inputs.chunk(2)[rank])
        torch.manual_seed(123)
        train(name, reference, inputs)
        for param, expected in zip(model.parameters(), reference.parameters()):
            actual = param if isinstance(model, DistributedDataParallel) else param.full_tensor()
            torch.testing.assert_close(actual, expected, msg=lambda msg, name=name: f'{name} {msg}')

    _check_sharded_parameters(rank, mesh)
    _check_fisher_mask(rank, mesh)


def _check_fisher_mask(rank, mesh):
    inputs = torch.tensor([[3.0, 2.0], [0.0, -4.0]])
    for ddp in (False, True):
        layer = torch.nn.Sequential(torch.nn.Linear(2, 1))
        model = DistributedDataParallel(layer) if ddp else fsdp.fully_shard(layer, mesh=mesh)
        param, bias = model.parameters()
        param.grad = torch.ones_like(param)
        bias.grad = torch.full_like(bias, 5.0)
        optimizer = build_optimizer(
            'ssam', [param], lr=0.1, fisher_closure=lambda model=model: [model(inputs[rank]).sum()]
        )
        optimizer.first_step()
        mask = optimizer.state[param]['mask']
        torch.testing.assert_close(mask if ddp else mask.full_tensor(), torch.tensor([[False, True]]))
        torch.testing.assert_close(param.grad, torch.ones_like(param))
        torch.testing.assert_close(bias.grad, torch.full_like(bias, 5.0))
        optimizer.second_step()


def _check_sharded_parameters(rank, mesh):
    def shard(tensor):
        return dtensor.distribute_tensor(tensor.detach(), mesh, [dtensor.Shard(0)]).requires_grad_()

    # Squaring these values in FP16 overflows before the reduction.
    x = torch.full((3, 2), 256.0, dtype=torch.float16)
    y = torch.arange(6, dtype=torch.float16).reshape_as(x)
    expected = torch.nn.functional.cosine_similarity(x.float().flatten(), y.float().flatten(), dim=0)
    torch.testing.assert_close(layer_cosine(shard(x), shard(y)), expected)

    param = make_parameter((3, 2), dtype=torch.complex64, grad=None)
    sharded = shard(param)
    unused = shard(torch.zeros(3))
    optimizer = build_optimizer('lbfgs', [sharded, unused], lr=0.1, max_iter=1)

    def complex_closure():
        sharded.grad = torch.full_like(sharded, 1 + 1j)
        return torch.tensor(1.0)

    optimizer.step(complex_closure)
    torch.testing.assert_close(sharded.full_tensor(), torch.full_like(param, -(1 + 1j) * 0.1 / 12))
    torch.testing.assert_close(unused.full_tensor(), torch.zeros(3))

    param = torch.eye(65, requires_grad=True)
    sharded = shard(param)
    for p in (param, sharded):
        p.grad = torch.ones_like(p)
        optimizer = build_optimizer('sara', [p], lr=0.01, threshold=2.0, lambda_rank=0.1)
        optimizer.step()
    torch.testing.assert_close(sharded.full_tensor(), param)
    torch.testing.assert_close(clip_grad_norm([sharded], sync=True), torch.tensor(65.0))
    torch.testing.assert_close(clip_grad_norm([param], sync=True), torch.tensor(65.0 * 2**0.5))
    torch.testing.assert_close(clip_grad_norm([param, sharded], max_norm=65.0, sync=True), torch.tensor(65.0 * 3**0.5))
    torch.testing.assert_close(sharded.grad.full_tensor(), torch.full_like(param, 1.0 / 3**0.5))

    for name in ('adahessian', 'sophiah'):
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

        sharded = shard(param)
        sharded.grad = torch.ones_like(sharded)
        optimizer = build_optimizer(name, [sharded])
        optimizer.step(hessian=[torch.full_like(param, 2.0)])
        torch.testing.assert_close(optimizer.state[sharded]['hessian'].full_tensor(), torch.full_like(param, 2.0))


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason='Gloo is unavailable')
def test_distributed_updates(tmp_path):
    if not hasattr(fsdp, 'fully_shard'):
        pytest.skip('FSDP2 is unavailable')
    run_distributed(_check_distributed_updates, tmp_path / 'store')
