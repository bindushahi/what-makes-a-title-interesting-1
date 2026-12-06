# Model Card: MPNet-MLP for Title Interest

## Model details
- Approach: all-mpnet-base-v2 title embeddings (768-d) + one-hot domain (4-d) -> PyTorch MLP (772 -> 32 -> 1, dropout 0.3, L1 loss), 3-seed ensemble, shrink k=1.0.
- Credit: Ian Slackta (Blue Cart Check), ARI 510 Phase 2b, run2. Code: https://github.com/Slackta/ari510 (title_run2_embed_mlp.py).
- Our role: reproduced his pipeline on the same 120 training titles, retrained the weights, and deployed it.
- Weights hosted at: https://huggingface.co/dibyadg/title-interest-mpnet-mlp
- Weights loading: hf_hub_download from Hugging Face at app startup.

## Intended use
Estimate how interesting a content title is (1-6) for YouTube, Reddit, article, and podcast titles. Research/demo use, not production decisions.

## Training data
120 single-rated titles from the competition (data/train.csv).

## Evaluation (full 30-title test set, MAE lower is better)
- MAE 0.547, RMSE 0.711, Spearman 0.565 (retrained weights).
- 2nd of 46 approaches on the full-30 leaderboard.

## Limitations
- Inter-annotator agreement is very low (Krippendorff's alpha = 0.150, exact agreement 22.9%). "Interesting" is highly subjective, so MAE around 0.55 is near the noise ceiling.
- Trained on single-rater labels; test labels are 6-rater means.
- Fails on spammy live-stream titles (e.g., "Portugal vs. Norway LIVE Stream Free") and generic trailer titles.
- Domain is coarse; no persona/platform-specific modeling.

## Ethical considerations
Titles come from public sources; no personal data. Predictions are estimates, not judgments about content quality.