# What Makes a Title Interesting?

Predicts how interesting a content title is (1-6) for YouTube, Reddit, article, and podcast titles.

Live app: https://dibyadg-title-interest-app.hf.space
Model: https://huggingface.co/dibyadg/title-interest-mpnet-mlp
Dataset: https://huggingface.co/datasets/Bindu1111/what-makes-title-interesting-dataset

## Introduction
People decide whether to click based on a title. This project collected 638 titles, had six annotators rate interest on a 1-6 Likert scale, and ran a class Kaggle competition (MAE metric). The deployed system uses the MPNet-MLP approach from Ian Slackta's run2 (full-30 MAE 0.547, 2nd of 46).

## Usage
Live app: https://dibyadg-title-interest-app.hf.space

Run locally:
pip install -r requirements.txt
python app.py

The model weights download automatically from Hugging Face on first run.

Example inputs:
- "We Found a SECRET UNDERWATER CITY in Minecraft" (youtube) -> about 2.76
- "My bananas committed mass suicide" (reddit) -> about 3-4
- "Portugal vs. Norway LIVE Stream Free" (article) -> model over-predicts; raters gave 1.5

## Documentation
Pipeline: title -> MPNet embedding (768-d) + domain one-hot (4-d) -> MLP (32 hidden, dropout 0.3, L1 loss) -> 3-seed average -> clip 1-6.

Candidate comparison (full-30 MAE):

| Candidate | MAE | RMSE | Spearman | Practical |
|---|---|---|---|---|
| Roshkrishna run4 (Claude) | 0.538 | 0.657 | 0.756 | paid API |
| Ian run2 (MPNet-MLP) | 0.547 | 0.711 | 0.565 | free, CPU |
| Venkat claude | 0.570 | 0.706 | 0.636 | paid API |
| Our TF-IDF + Ridge | 0.693 | 0.786 | 0.451 | free, CPU |
| ChatGPT zero-shot | 0.944 | 1.182 | 0.175 | manual |

We chose Ian run2: near-best accuracy, free CPU, no API key.

## Contributions
- Dibya Gyawali: model selection, app, HF model upload, deployment, docs.
- Groupmate: leaderboard analysis, mistake analysis, dataset statistics.
- Ian Slackta: MPNet-MLP approach (credited).
- Daud Jan: Domain Median (discussed in analysis).

## Limitations
- Low agreement (Krippendorff's alpha = 0.150, exact agreement 22.9%): "interesting" is subjective; MAE about 0.55 is near the ceiling.
- Hardest titles (DRISHYAM trailer, Portugal vs Norway spam) are not the high-disagreement ones; models fail on genuinely hard titles.
- Trained on single-rater labels; test labels are 6-rater means.
- Domain-level cues only; no persona/platform-specific modeling.