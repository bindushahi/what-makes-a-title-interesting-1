"""Ian Slackta's MPNet-MLP model for predicting title interest (1-6).

Reproduction of run2 from github.com/Slackta/ari510:
  all-mpnet-base-v2 title embeddings + one-hot domain -> PyTorch MLP
  (hidden 32, dropout 0.3, L1 loss, 3-seed ensemble, shrink k=1.0).

Weights are loaded from Hugging Face:
  https://huggingface.co/dibyadg/title-interest-mpnet-mlp

Credited to Ian Slackta (Blue Cart Check), ARI 510 Phase 2b.
"""
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

ENCODER = "sentence-transformers/all-mpnet-base-v2"
DOMAINS = ["article", "podcast", "reddit", "youtube"]
HIDDEN, DROPOUT = 32, 0.3
N_ENSEMBLE = 3

HF_REPO = "dibyadg/title-interest-mpnet-mlp"
HF_FILE = "ian_mpnet_mlp.pt"


class MLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(d_in, HIDDEN), nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


_encoder = None


def get_encoder():
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(ENCODER, device="cuda" if torch.cuda.is_available() else "cpu")
    return _encoder


def embed(texts):
    return get_encoder().encode(list(texts), batch_size=32,
                                normalize_embeddings=True, convert_to_numpy=True)


def onehot(domains):
    return np.stack([(np.array(domains) == d).astype(np.float32) for d in DOMAINS], axis=1)


def features(title, domain):
    return np.hstack([embed([title]), onehot([domain])]).astype(np.float32)


def load_model(path=None):
    if path is None:
        path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE, repo_type="model")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    models = []
    for sd in ckpt["state_dicts"]:
        m = MLP(ckpt["d_in"])
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models, float(ckpt["mu"]), float(ckpt["k"])


def predict(models, mu, k, title, domain):
    x = torch.tensor(features(title, domain))
    with torch.no_grad():
        seed_preds = [float(m(x).item()) + mu for m in models]
    mean_pred = float(np.mean(seed_preds))
    final = float(np.clip(mu + k * (mean_pred - mu), 1, 6))
    return final, seed_preds