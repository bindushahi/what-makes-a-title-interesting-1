"""Reproduce Ian Slackta's run2 training and save the 3-seed ensemble."""
import os, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.model import MLP, embed, onehot, N_ENSEMBLE

SEED = 42
EPOCHS, WEIGHT_DECAY, LR, BATCH = 20, 0.1, 1e-3, 16
SHRINK_K = 1.0
TRAIN_CSV = "data/train.csv"
OUT = "models/ian_mpnet_mlp.pt"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one(X, y, seed):
    set_seed(seed)
    mu = float(y.mean())
    model = MLP(X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.L1Loss()
    Xt, yt = torch.tensor(X), torch.tensor(y - mu, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(Xt), generator=g).split(BATCH):
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    return model, mu


def main():
    df = pd.read_csv(TRAIN_CSV)
    y = df["interest"].to_numpy(np.float32)
    print(f"Loaded {len(df)} training titles")
    print("Embedding titles with all-mpnet-base-v2 ...")
    X = np.hstack([embed(df["title"]), onehot(df["domain"])]).astype(np.float32)
    print("Feature shape:", X.shape)
    state_dicts = []
    for k in range(N_ENSEMBLE):
        print(f"Training seed {SEED + k} ...")
        model, _ = train_one(X, y, SEED + k)
        state_dicts.append(model.state_dict())
    os.makedirs("models", exist_ok=True)
    torch.save({
        "state_dicts": state_dicts,
        "mu": float(y.mean()),
        "k": SHRINK_K,
        "d_in": int(X.shape[1]),
        "encoder": "sentence-transformers/all-mpnet-base-v2",
        "credit": "Ian Slackta (Blue Cart Check), ARI 510 Phase 2b run2",
    }, OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
