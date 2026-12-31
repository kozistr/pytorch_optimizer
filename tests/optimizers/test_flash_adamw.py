from unittest.mock import patch

import pytest
import torch
from torch import nn

from pytorch_optimizer.optimizer import load_optimizer
from pytorch_optimizer.optimizer.flash_adamw import compute_ecc_bits, reconstruct_fp32_param
from tests.fixtures import TrainingModel, make_parameter
from tests.utils import build_optimizer


class TestFlashAdamw:
    def test_relative_weight_decay(self):
        param = nn.Parameter(torch.ones(1))
        param.grad = torch.zeros_like(param)
        optimizer = build_optimizer('flashadamw', [param], lr=0.0, weight_decay=0.2, decouple_lr=True, quantize=False)

        optimizer.step()
        torch.testing.assert_close(param, torch.ones_like(param), rtol=0.0, atol=0.0)

        group = optimizer.param_groups[0]
        group.update(lr=0.1, initial_lr=0.1)
        optimizer.step()

        group['lr'] = 0.05
        optimizer.step()
        torch.testing.assert_close(param, torch.tensor([0.72]))

        group['initial_lr'] = 0.0
        with pytest.raises(ValueError, match='initial_lr must be positive'):
            optimizer.step()

    @pytest.mark.parametrize('mode', ['eager', 'compiled', 'legacy_compiler'])
    def test_flash_adamw_quantized_state_and_compressed_state_dict(self, mode, monkeypatch):
        param = nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
        param.grad = torch.tensor([0.2, -0.3, 0.4])

        optimizer = build_optimizer('flashadamw', [param], lr=1e-2, weight_decay=0.0)
        if mode == 'legacy_compiler':
            monkeypatch.setattr('pytorch_optimizer.optimizer.flash_adamw._inductor.list_options', list)

        if mode != 'eager':
            with patch('torch.compile', side_effect=lambda step, **_: step):
                optimizer._compile_foreach()

        optimizer.step()

        torch.testing.assert_close(param, torch.tensor([0.99, -1.99, 2.99]))

        state = optimizer.state[param]
        assert state['exp_avg::quantized'].dtype == torch.int8
        assert state['exp_avg_sq::quantized'].dtype == torch.uint8
        assert state['exp_avg::scales'].dtype == torch.float16

        assert 'exp_avg' not in state
        assert optimizer.state_dict()['state'][0]['exp_avg::quantized'].dtype == torch.int8

    def test_flash_adamw_empty_quantized_state(self):
        param = nn.Parameter(torch.empty(0))
        param.grad = torch.empty(0)

        optimizer = build_optimizer('flashadamw', [param], lr=1e-2, weight_decay=0.0)
        for _ in range(2):
            optimizer.step()

        state = optimizer.state[param]
        assert state['exp_avg::quantized'].numel() == 0
        assert state['exp_avg::scales'].numel() == 0

    @pytest.mark.parametrize(
        ('quantize', 'compress', 'restored_quantize', 'dtype'),
        [
            (True, True, False, torch.float32),
            (True, False, True, torch.float32),
            (False, False, False, torch.float32),
            (False, False, False, torch.float64),
        ],
    )
    def test_checkpoint_state_formats(self, quantize, compress, restored_quantize, dtype):
        param = make_parameter((3,), grad=1.0, dtype=dtype)
        optimizer = build_optimizer('flashadamw', [param], quantize=quantize, compress_state_dict=compress)
        optimizer.step()
        checkpoint = optimizer.state_dict()
        assert ('exp_avg::quantized' in checkpoint['state'][0]) == (quantize and compress)
        checkpoint['param_groups'][0]['quantize'] = restored_quantize

        restored_param = param.detach().to(torch.float32).clone().requires_grad_()
        restored = build_optimizer('flashadamw', [restored_param], quantize=restored_quantize)
        restored.load_state_dict(checkpoint)

        state = restored.state[restored_param]
        assert ('exp_avg::quantized' in state) == restored_quantize
        assert ('exp_avg' in state) != restored_quantize

        restored_param.grad = torch.ones_like(restored_param)
        restored.step()

        torch.testing.assert_close(restored_param, torch.full_like(restored_param, -0.00199999), atol=1e-6, rtol=1e-5)

    def test_empty_checkpoint(self):
        optimizer = build_optimizer('flashadamw', [make_parameter(grad=None)], quantize=False)
        optimizer.load_state_dict(optimizer.state_dict())
        assert list(optimizer.state_dict()['state'].values()) == [{}]

    @pytest.mark.parametrize(('master_weight_bits', 'error_dtype'), [(24, torch.int8), (32, torch.int16)])
    def test_flash_adamw_master_weight_bits(self, master_weight_bits, error_dtype):
        model = TrainingModel(dtype=torch.bfloat16)
        for param in model.parameters():
            param.grad = torch.ones_like(param)

        optimizer = build_optimizer(
            'flashadamw',
            model.parameters(),
            lr=1e-2,
            weight_decay=0.0,
            quantize=False,
            master_weight_bits=master_weight_bits,
        )
        optimizer.step()

        fp32_state = optimizer.get_fp32_model_state_dict(model)
        assert all(tensor.dtype == torch.float32 for tensor in fp32_state.values())
        assert all(state['error_bits'].dtype == error_dtype for state in optimizer.state.values())

        updated = {name: tensor.add(0.01) for name, tensor in fp32_state.items()}
        optimizer.set_fp32_model_state_dict(model, updated)

        tolerance = 0.0 if master_weight_bits == 32 else 1e-2
        torch.testing.assert_close(optimizer.get_fp32_model_state_dict(model), updated, atol=tolerance, rtol=0.0)

    def test_bf16_master_checkpoint(self):
        model = nn.Linear(4, 1, bias=False, dtype=torch.bfloat16)
        param = model.weight
        param.grad = torch.zeros_like(param)
        optimizer = build_optimizer('flashadamw', [param], master_weight_bits=32, weight_decay=0.0)
        values = torch.tensor([[-0.0, 1.00390625, -1.0000001192092896, 0.99999994]])
        optimizer.set_fp32_model_state_dict(model, {'weight': values})
        optimizer.step()
        optimizer.load_state_dict(optimizer.state_dict())
        restored = optimizer.get_fp32_model_state_dict(model)['weight']
        torch.testing.assert_close(restored.view(torch.int32), values.view(torch.int32))

        legacy = optimizer.state_dict()
        state = legacy['state'][0]
        state.pop('error_bits_version')
        state['error_bits'] = compute_ecc_bits(values, param, 4)
        expected = reconstruct_fp32_param(param, state['error_bits'])
        optimizer.load_state_dict(legacy)
        optimizer.step()
        torch.testing.assert_close(optimizer.get_fp32_model_state_dict(model)['weight'], expected, atol=0, rtol=0)

    def test_flash_adamw_fresh_fp32_model_state_dict(self):
        model = TrainingModel(dtype=torch.bfloat16)

        optimizer = build_optimizer(
            'flashadamw',
            model.parameters(),
            lr=1e-2,
            weight_decay=0.0,
            quantize=False,
            master_weight_bits=24,
        )

        initial = optimizer.get_fp32_model_state_dict(model)
        assert all(tensor.dtype == torch.float32 for tensor in initial.values())

        optimizer.set_fp32_model_state_dict(model, {'missing.weight': torch.ones(1)})
        updated = {name: tensor.add(0.01) for name, tensor in initial.items()}

        optimizer.set_fp32_model_state_dict(model, updated)
        assert all('error_bits' in state for state in optimizer.state.values())

    def test_flash_adamw_ecc_helpers(self):
        fp32_param = torch.tensor([1.01, -2.02], dtype=torch.float32)
        narrow_param = fp32_param.to(torch.bfloat16)
        error_bits = compute_ecc_bits(fp32_param, narrow_param, master_byte_width=3)
        reconstructed = reconstruct_fp32_param(narrow_param, error_bits)

        assert error_bits.dtype == torch.int8
        torch.testing.assert_close(reconstructed, fp32_param, atol=1e-2, rtol=1e-5)

        with pytest.raises(ValueError):
            compute_ecc_bits(fp32_param.to(torch.float16), narrow_param, master_byte_width=3)
        with pytest.raises(ValueError):
            compute_ecc_bits(fp32_param, fp32_param, master_byte_width=3)
        with pytest.raises(ValueError):
            compute_ecc_bits(fp32_param, narrow_param, master_byte_width=2)

        with pytest.raises(ValueError):
            reconstruct_fp32_param(fp32_param, error_bits)
        with pytest.raises(ValueError):
            reconstruct_fp32_param(narrow_param, torch.ones_like(narrow_param))

    def test_flash_adamw_numerics_guard_and_stats(self):
        param = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
        optimizer = build_optimizer(
            'flashadamw', [param], lr=1e-3, weight_decay=0.0, quantize=False, check_numerics=True
        )

        optimizer.recompute_param_stats()
        optimizer.maybe_check_numerics(param, lr=0.0, master_byte_width=0)

        param.data.zero_()
        optimizer.param_absmax.pop(id(param), None)
        optimizer.maybe_check_numerics(param, lr=1e-3, master_byte_width=0)

        param.data.fill_(1.0)
        optimizer.param_absmax[id(param)] = float('nan')
        optimizer.maybe_check_numerics(param, lr=1e-3, master_byte_width=0)

        optimizer.param_absmax[id(param)] = 1.0
        with pytest.raises(ArithmeticError):
            optimizer.maybe_check_numerics(param, lr=1e-12, master_byte_width=2)

        empty_param = nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
        empty_optimizer = build_optimizer('flashadamw', [empty_param], lr=1e-3, weight_decay=0.0, quantize=False)
        empty_optimizer.recompute_param_stats()
        assert empty_optimizer.param_absmax[id(empty_param)] == 0.0

    def test_flash_adamw_parameters(self):
        with pytest.raises(ValueError):
            load_optimizer('flashadamw')(None, master_weight_bits=16)

        with pytest.raises(NotImplementedError):
            load_optimizer('flashadamw')(None, fused=True)

        with pytest.raises(ValueError):
            load_optimizer('flashadamw')([nn.Parameter(torch.ones(1))], master_weight_bits=24)
