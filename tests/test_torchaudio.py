from copy import deepcopy

import pytest
import torch
from hypothesis import given
from torch import Tensor, nn
from torch.nn import functional as F
from torchaudio.models import HuBERTPretrainModel as ReferenceHuBERT
from torchaudio.models import hubert_pretrain_base

from minimal_hubert import HuBERTPretrain as MyHuBERT

from .conftest import hypothesis_settings, waveforms


@pytest.fixture(scope="module")
def torchaudio_hubert(device: torch.device) -> ReferenceHuBERT:
    return hubert_pretrain_base().eval().to(device)


@pytest.fixture(scope="module")
def num_classes(torchaudio_hubert: ReferenceHuBERT) -> int:
    label_embeddings = torchaudio_hubert.logit_generator.label_embeddings
    assert isinstance(label_embeddings, Tensor)
    return label_embeddings.size(0)


@pytest.fixture(scope="module")
def my_hubert(torchaudio_hubert: ReferenceHuBERT, num_classes: int, device: torch.device) -> MyHuBERT:
    model = MyHuBERT(num_classes).eval().to(device)
    model.load_state_dict(torchaudio_hubert.state_dict())
    return model


@given(waveforms=waveforms())
@hypothesis_settings
def test_torchaudio_encoder_forward(
    my_hubert: MyHuBERT,
    torchaudio_hubert: ReferenceHuBERT,
    device: torch.device,
    waveforms: Tensor,
) -> None:
    waveforms = waveforms.to(device)
    x, _ = torchaudio_hubert.wav2vec2(waveforms)
    y = my_hubert.feature_extractor(waveforms)
    y = my_hubert.feature_projection(y)
    y = my_hubert.encoder(y)
    torch.testing.assert_close(x, y)


@given(waveforms=waveforms())
@hypothesis_settings
def test_torchaudio_encoder_intermediate(
    my_hubert: MyHuBERT,
    torchaudio_hubert: ReferenceHuBERT,
    device: torch.device,
    waveforms: Tensor,
) -> None:
    waveforms = waveforms.to(device)
    x, _ = torchaudio_hubert.wav2vec2.extract_features(waveforms)
    y = my_hubert.get_intermediate_outputs(waveforms, before_residual=False)
    for xi, yi in zip(x, y, strict=True):
        torch.testing.assert_close(xi, yi)


def get_mask(shape: tuple[int, ...]) -> Tensor:
    torch.manual_seed(0)
    proba = 0.5
    return torch.randn(shape, dtype=torch.float32) > proba


class DummyMaskGenerator(nn.Module):
    def __init__(self, embedding: nn.Parameter) -> None:
        super().__init__()
        self.mask_embedding = embedding

    def forward(self, x: Tensor, _: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        mask = get_mask((x.size(0), x.size(1))).to(x.device)
        x[mask] = self.mask_embedding.to(x.dtype)
        return x, mask


def torchaudio_hubert_loss(
    logit_m: Tensor,
    logit_u: Tensor | None,
    feature_penalty: Tensor,
    masked_weight: float,
    unmasked_weight: float,
    feature_weight: float,
    reduction: str,
) -> Tensor:
    """From https://github.com/pytorch/audio/blob/main/examples/hubert/loss/hubert_loss.py.

    Returns:
        The loss as defined in the torchaudio repository.

    """
    loss = feature_penalty * feature_weight * logit_m.shape[0]
    target_m = torch.zeros(logit_m.shape[0], dtype=torch.long, device=logit_m.device)
    loss_m = F.cross_entropy(logit_m, target_m, reduction=reduction)
    loss += loss_m * masked_weight
    if logit_u is not None:
        target_u = torch.zeros(logit_u.shape[0], dtype=torch.long, device=logit_m.device)
        loss_u = F.cross_entropy(logit_u, target_u, reduction=reduction)
        loss += loss_u * unmasked_weight
    return loss


@given(waveforms=waveforms())
@hypothesis_settings
def test_torchaudio_loss(
    my_hubert: MyHuBERT,
    torchaudio_hubert: ReferenceHuBERT,
    num_classes: int,
    device: torch.device,
    waveforms: Tensor,
) -> None:
    waveforms = waveforms.to(device)
    torchaudio_copy = deepcopy(torchaudio_hubert)
    mask_embedding = torchaudio_copy.mask_generator.mask_embedding
    assert isinstance(mask_embedding, nn.Parameter)
    torchaudio_copy.mask_generator = DummyMaskGenerator(mask_embedding)
    shape = (waveforms.size(0), my_hubert.feature_extractor(waveforms).shape[1])
    labels = torch.randint(0, num_classes, shape, device=waveforms.device)
    mask = get_mask(shape).to(waveforms.device)
    x = torchaudio_hubert_loss(
        *torchaudio_copy(waveforms, labels),
        masked_weight=1.0,
        unmasked_weight=0.0,
        feature_weight=1.0,
        reduction="sum",
    )
    y = my_hubert(waveforms, labels, mask=mask, attention_mask=None)[0].mean()
    torch.testing.assert_close(x / mask.sum(), y)
