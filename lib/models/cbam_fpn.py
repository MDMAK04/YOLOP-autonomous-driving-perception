import torch
from torch import nn
from lib.models import get_net

class CBAM(nn.Module):
    def __init__(self, channels=256, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels//reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels//reduction, channels, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def attention_maps(self, x):
        avg = x.mean(dim=(2,3), keepdim=True)
        mx = x.amax(dim=(2,3), keepdim=True)
        channel = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        weighted = x * channel
        spatial = torch.sigmoid(self.spatial(torch.cat([
            weighted.mean(1,keepdim=True), weighted.amax(1,keepdim=True)], dim=1)))
        return channel, spatial

    def forward(self, x):
        channel, spatial = self.attention_maps(x)
        return x * channel * spatial

class FPNWithAttention(nn.Module):
    def __init__(self, concat):
        super().__init__()
        self.index, self.from_ = concat.index, concat.from_
        self.concat = concat
        self.cbam = CBAM()
        self.register_buffer("alpha", torch.tensor(0.1))

    def forward(self, inputs):
        x = self.concat(inputs)
        return x + self.alpha * (self.cbam(x) - x)

def build_model(cfg, variant, weights):
    model = get_net(cfg)
    assert len(model.model)==43 and model.detector_index==24
    assert list(model.seg_out_idx)==[33,42]
    assert model.model[16].from_ == [-1,4]
    assert model.model[25].from_ == 16 and model.model[34].from_ == 16
    # Seuls les fichiers locaux de confiance (poids des auteurs / nos checkpoints).
    checkpoint = torch.load(weights, map_location='cpu', weights_only=False)
    if variant == 'cbam':
        model.model[16] = FPNWithAttention(model.model[16])
        if any(k.startswith('model.16.cbam.') for k in checkpoint['state_dict']):
            model.load_state_dict(checkpoint['state_dict'], strict=True)
        else:
            result = model.load_state_dict(checkpoint['state_dict'], strict=False)
            expected = {k for k in model.state_dict() if k.startswith('model.16.cbam.') or k=='model.16.alpha'}
            assert set(result.missing_keys)==expected and not result.unexpected_keys
    else:
        assert variant == 'original'
        model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.nc, model.gr = 1, 1.0
    return model

def freeze_encoder(model):
    model.requires_grad_(False)
    for i in range(17,43):
        model.model[i].requires_grad_(True)
    if isinstance(model.model[16], FPNWithAttention):
        model.model[16].cbam.requires_grad_(True)

def train_mode(model):
    # BN gelées partout, les convolutions des décodeurs restent entraînables.
    # Detect seul passe en mode train afin de retourner ses trois tenseurs bruts.
    model.eval()
    model.model[model.detector_index].train()