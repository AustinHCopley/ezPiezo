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
        root_logits, quality_logits = model(x)
        assert root_logits.shape == (4, N_ROOTS)
        assert quality_logits.shape == (4, N_QUALITIES)

    def test_param_count(self, model):
        total = sum(p.numel() for p in model.parameters())
        assert 400_000 < total < 800_000

    def test_gradient_flow(self, model):
        x = torch.randn(2, 1, 144, 128)
        root_logits, quality_logits = model(x)

        loss = root_logits.sum() + quality_logits.sum()
        loss.backward()

        has_grad = [p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()]
        assert all(has_grad), "Some parameters have no gradient"

    def test_eval_mode_deterministic(self, model):
        model.eval()
        x = torch.randn(2, 1, 144, 64)
        r1, q1 = model(x)
        r2, q2 = model(x)
        assert torch.equal(r1, r2)
        assert torch.equal(q1, q2)

    def test_custom_head_sizes(self):
        model = ChordModel(n_roots=7, n_qualities=3)
        x = torch.randn(2, 1, 144, 64)
        r, q = model(x)
        assert r.shape == (2, 7)
        assert q.shape == (2, 3)
