import pandas as pd, numpy as np
from src.model import load_model, predict
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr

models, mu, k = load_model()  # loads models/ian_mpnet_mlp.pt (local, for this scoring step)
test = pd.read_csv("data/test.csv")
sol = pd.read_csv("data/solution.csv")
truth = sol.set_index("title_id")["interest"]

preds = []
for _, row in test.iterrows():
    final, _ = predict(models, mu, k, row["title"], row["domain"])
    preds.append({"title_id": row["title_id"], "interest": round(final, 4)})

pred_df = pd.DataFrame(preds)
pred_df.to_csv("predictions_ian_retrained.csv", index=False)

y = truth.reindex(pred_df["title_id"]).values
p = pred_df["interest"].values
print(f"MAE  = {mean_absolute_error(y, p):.3f}")
print(f"RMSE = {np.sqrt(mean_squared_error(y, p)):.3f}")
print(f"Spearman = {spearmanr(p, y)[0]:.3f}")
