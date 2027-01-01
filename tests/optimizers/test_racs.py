import pytest
import torch

from pytorch_optimizer.optimizer.racs import Alice
from tests.fixtures import make_parameter
from tests.utils import build_optimizer


@pytest.mark.parametrize('optimizer_name', ['racs', 'alice'])
def test_non_linear_parameters(optimizer_name):
    params = [make_parameter(shape, grad=1.0) for shape in ((4, 8, 1), (4, 8, 2, 2))]
    optimizer = build_optimizer(optimizer_name, params, rank=4, leading_basis=2)
    optimizer.step()
    assert all(torch.isfinite(param).all() for param in params)


def test_alice_compensation_cuda_graph(device):
    if device.type != 'cuda':
        pytest.skip('CUDA graph capture requires CUDA')

    grad = torch.ones(4, 2, device=device)
    u = torch.eye(4, 1, device=device)
    p = torch.ones(2, device=device)
    phi = torch.zeros(1, device=device)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        Alice.compensation(grad, u, p, phi, 1.5, 0.0, 1)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _, norm = Alice.compensation(grad, u, p, phi, 1.5, 0.0, 1)

    graph.replay()
    torch.testing.assert_close(norm, grad[1:].norm())
    phi.fill_(1.0)
    graph.replay()
    torch.testing.assert_close(norm, phi.squeeze() * 1.5)
