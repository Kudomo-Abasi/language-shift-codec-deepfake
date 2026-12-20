from .aasist import AASIST
from .aasist_official import AASISTOfficial
from .lcnn import LCNN
from .melcnn import MelCNN
from .rawnet2 import RawNet2
from .wav2vec2 import Wav2Vec2ASV

REGISTRY = {
    "aasist": AASIST,
    "aasist_official": AASISTOfficial,
    "lcnn": LCNN,
    "melcnn": MelCNN,
    "rawnet2": RawNet2,
    "wav2vec2": Wav2Vec2ASV,
}


def build_model(name: str, **kwargs):
    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)


__all__ = ["AASIST", "AASISTOfficial", "LCNN", "MelCNN", "RawNet2", "Wav2Vec2ASV", "REGISTRY", "build_model"]
