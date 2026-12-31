import pytest
import torch

from pytorch_optimizer.optimizer.psgd import apply_factors, initialize_q_expressions, precondition_update_prob_schedule
from pytorch_optimizer.optimizer.utils.psgd import (
    damped_pair_vg,
    norm_lower_bound,
    triu_with_diagonal_and_above,
    update_precondition_dense,
    woodbury_identity,
)
from tests.fixtures import make_parameter
from tests.utils import build_optimizer


@pytest.mark.parametrize('probability', [1.0, precondition_update_prob_schedule()])
def test_kron_optimizer(probability):
    params = [make_parameter(shape, grad=1.0) for shape in ((1, 1), (1,))]
    optimizer = build_optimizer(
        'kron',
        params,
        weight_decay=1e-3,
        pre_conditioner_update_probability=probability,
        balance_prob=1.0,
        mu_dtype=torch.bfloat16,
    )
    optimizer.step()
    for param in params:
        assert torch.isfinite(param).all()
        assert torch.count_nonzero(param) == param.numel()


class TestPSGDUtils:
    def test_rectangular_factors(self, device):
        grad = torch.arange(1, 7, dtype=torch.float64, device=device).reshape(2, 3)
        left = torch.tensor([[1.0, -0.5], [0.0, 2.0]], dtype=grad.dtype, device=device)
        right = torch.tensor([[1.0, 0.5, 0.2], [0.0, 1.5, -0.2], [0.0, 0.0, 2.0]], dtype=grad.dtype, device=device)

        for factor in (right, right.diagonal()):
            matrix = torch.kron(left, right if factor.ndim == 2 else torch.diag(factor))
            expected = matrix @ grad.flatten()
            torch.testing.assert_close(apply_factors(grad, [left, factor], squared=False), expected.reshape_as(grad))
            torch.testing.assert_close(
                apply_factors(grad, [left, factor], squared=True), (matrix.T @ expected).reshape_as(grad)
            )

    def test_legacy_expressions(self):
        param = make_parameter((2, 3), grad=0.1)
        optimizer = build_optimizer('kron', [param], pre_conditioner_update_probability=1.0, balance_prob=0.0)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            optimizer.step()
            checkpoint = optimizer.state_dict()
            state = checkpoint['state'][0]
            state['expressions'] = ('an,bo,no->ab', state.pop('q_expressions'), 'an,bo,aA,bB,AB->no')
            restored = build_optimizer('kron', [param])
            restored.load_state_dict(checkpoint)
            before = param.detach().clone()
            restored.step()
            assert torch.isfinite(param).all()
            assert not torch.equal(param, before)

    def test_damped_pair_vg(self):
        x = torch.zeros(2)
        torch.testing.assert_close(damped_pair_vg(x)[1], x)

    def test_norm_lower_bound(self):
        x = torch.zeros(1)
        y = norm_lower_bound(x)
        torch.testing.assert_close(y, x.squeeze())

        x = torch.FloatTensor([[1, 1]])
        y = norm_lower_bound(x)
        torch.testing.assert_close(y, torch.tensor(1.4142135))

        x = torch.FloatTensor([[2, 1], [2, 1]])
        y = norm_lower_bound(x)
        torch.testing.assert_close(y, torch.tensor(3.16227769))

    def test_woodbury_identity(self):
        x = torch.FloatTensor([[1]])
        woodbury_identity(x, x, x)
        torch.testing.assert_close(x, torch.tensor([[0.5]]))

    def test_triu_with_diagonal_and_above(self):
        x = torch.FloatTensor([[1, 2], [3, 4]])
        y = triu_with_diagonal_and_above(x)
        torch.testing.assert_close(y, torch.FloatTensor([[1, 4], [0, 4]]))

    def test_update_precondition_dense(self):
        q = torch.FloatTensor([[1]])
        torch.testing.assert_close(update_precondition_dense(q, [q], [q]), q)

    def test_initialize_q_expressions(self):
        x = torch.zeros(1)
        _ = initialize_q_expressions(x.squeeze(), 0.0, 0, 0, None)

        with pytest.raises(ValueError):
            initialize_q_expressions(x.expand(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1), 0.0, 0, 0, None)

        with pytest.raises(NotImplementedError):
            initialize_q_expressions(x, 0.0, 0, 0, 'invalid')

        for memory_save_mode in ('one_diag', 'all_diag', 'smart_one_diag'):
            initialize_q_expressions(torch.FloatTensor([[1], [2]]), 0.0, 0, 0, memory_save_mode)
