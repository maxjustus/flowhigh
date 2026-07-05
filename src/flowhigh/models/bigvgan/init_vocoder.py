import json
import torch

from .models import BigVGAN
from .env import AttrDict


def init_bigvgan(config, checkpoint, vocoder_freeze=False, device=None):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(config) as f:
        h = AttrDict(json.load(f))

    vocoder = BigVGAN(h)
    checkpoint_dict = torch.load(checkpoint, map_location=device)
    vocoder.load_state_dict(checkpoint_dict['generator'])
    _ = vocoder.to(device).eval()
    vocoder.remove_weight_norm()

    if vocoder_freeze == True:
        for param in vocoder.parameters():
            param.requires_grad = False

    return vocoder
