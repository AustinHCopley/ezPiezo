import pytest
import torch

from string_theory.data.vocab import N_QUALITIES, N_ROOTS
from string_theory.models.crnn import CRNN, ChordModel


class TestCRNN:
    @pytest.fixture
    def backbone(self):
        return CRNN()

    def test_output_shape(self, backbone):
        x = torch.randn(4, 1, 144, 128)
        out = backbone(x)
        assert out.shape == (4, backbone.embedding_dim)

    def test_embedding_dim(self, backbone):
        assert backbone.embedding_dim == 128

    def test_single_sample(self, backbone):
        x = torch.randn(1, 1, 144, 128)
        out = backbone(x)
        assert out.shape == (1, 128)

    def test_variable_time_length(self, backbone):
        for t in [32, 64, 128, 256]:
            x = torch.randn(2, 1, 144, t)
            out = backbone(x)
            assert out.shape == (2, 128)

    def test_custom_channels(self):
        model = CRNN(channels=(8, 16, 32), gru_hidden=32)
        x = torch.randn(2, 1, 144, 64)
        out = model(x)
        assert out.shape == (2, 64)


class TestChordModel:
    @pytest.fixture
    def model(self):
        return ChordModel()

    def test_output_shapes(self, model):
        x = torch.randn(4, 1, 144, 128)
        out = model(x)
        assert out["root"].shape == (4, N_ROOTS)
        assert out["quality"].shape == (4, N_QUALITIES)
        assert out["pitch"].shape == (4, 12)
        assert out["bass"].shape == (4, 12)

    def test_param_count(self, model):
        total = sum(p.numel() for p in model.parameters())
        assert 400_000 < total < 800_000

    def test_gradient_flow(self, model):
        x = torch.randn(2, 1, 144, 128)
        out = model(x)

        loss = sum(v.sum() for v in out.values())
        loss.backward()

        has_grad = [p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()]
        assert all(has_grad), "Some parameters have no gradient"

    def test_eval_mode_deterministic(self, model):
        model.eval()
        x = torch.randn(2, 1, 144, 64)
        o1 = model(x)
        o2 = model(x)
        for k in o1:
            assert torch.equal(o1[k], o2[k])

    def test_custom_head_sizes(self):
        model = ChordModel(n_roots=7, n_qualities=3)
        x = torch.randn(2, 1, 144, 64)
        out = model(x)
        assert out["root"].shape == (2, 7)
        assert out["quality"].shape == (2, 3)
