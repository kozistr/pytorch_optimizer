import pytest
import torch

from pytorch_optimizer.optimizer import DynamicLossScaler, load_optimizer
from tests.fixtures import TrainingModel
from tests.utils import build_optimizer, sphere_loss


class TestLomo:
    @pytest.mark.parametrize('optimizer_name', ['lomo', 'adalomo'])
    def test_lomo_deepspeed_zero3(self, optimizer_name):
        model = TrainingModel()

        model.fc1.weight.__setattr__('ds_tensor', 0)

        optimizer = build_optimizer(optimizer_name, model)
        optimizer.init_group({})

        assert str(optimizer).lower() == optimizer_name

    def test_lomo_clip_grad_norm_with_fp16(self):
        model = TrainingModel()

        model.fc1.weight.data = model.fc1.weight.data.to(torch.float16)

        with pytest.raises(ValueError):
            load_optimizer('lomo')(model, clip_grad_norm=None)

    def test_lomo_fused_backward(self):
        optimizer = build_optimizer('lomo', TrainingModel(), clip_grad_norm=1.0)
        with pytest.raises(ValueError):
            optimizer.fused_backward(loss=0.1, lr=0.1)

    @pytest.mark.parametrize('optimizer_name', ['lomo', 'adalomo'])
    @pytest.mark.parametrize('precision', [16, 32])
    def test_lomo_optimizer(self, optimizer_name, precision):
        model = TrainingModel()

        model.fc1.bias.grad = torch.randn_like(model.fc1.bias)

        if precision == 16:
            model.fc1.weight.data = model.fc1.weight.data.to(torch.float16)
            model.fc1.weight.grad = torch.zeros_like(model.fc1.weight)

        optimizer = build_optimizer(optimizer_name, model, clip_grad_norm=1.0, clip_grad_value=1.0)

        if precision == 16:
            optimizer.clip_coef = 0.9

        parameters = iter(model.parameters())

        loss = sphere_loss(next(parameters))
        optimizer.grad_norm(loss)
        optimizer.fused_backward(loss, lr=0.1)

        loss = sphere_loss(next(parameters))
        optimizer.grad_norm(loss)
        optimizer.fused_backward(loss, lr=0.1)

        if optimizer_name == 'lomo':
            param = next(model.parameters())
            previous = param.detach().clone()
            param.grad = torch.full_like(param, torch.inf)

            optimizer.grad_func(0)

            assert param.grad is None
            torch.testing.assert_close(param, previous)

    def test_dynamic_scaler(self):
        scaler = DynamicLossScaler(init_scale=2.0 ** 15, scale_window=1, threshold=1e-2)  # fmt: skip
        scaler.decrease_loss_scale()
        scaler.update_scale(overflow=False)
        assert scaler.loss_scale == 2.0 ** 15

    def test_dynamic_scaler_resets_overflow_history_on_growth(self):
        scaler = DynamicLossScaler(init_scale=8.0, scale_window=2, tolerance=0.75)

        # The first overflow is tolerated: 1 / 2 < 0.75.
        for overflow in (False, True, False, False):
            scaler.update_scale(overflow=overflow)
        assert scaler.loss_scale == 16.0
        assert scaler.overflows_since_rescale == 0

        # One overflow in two events at the *new* scale is tolerated.
        for overflow in (False, True):
            scaler.update_scale(overflow=overflow)
        assert scaler.loss_scale == 16.0
        assert scaler.overflows_since_rescale == 1

        # Consecutive overflows eventually reach tolerance, then reset history.
        for _ in range(2):
            scaler.update_scale(overflow=True)
        assert scaler.loss_scale == 8.0
        assert scaler.overflows_since_rescale == 0
