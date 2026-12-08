# What Makes a Title Interesting?

Predicts how interesting a content title is (1-6) for YouTube, Reddit, article, and podcast titles.

**Live app:** https://dibyadg-title-interest-app.hf.space
**Model weights:** https://huggingface.co/dibyadg/title-interest-mpnet-mlp
**Dataset:** https://huggingface.co/datasets/Bindu1111/what-makes-title-interesting-dataset

## Introduction

People decide whether to click based on a title. This project collected 638 titles, had six annotators rate interest on a 1-6 Likert scale, and ran a class Kaggle competition (MAE metric). The deployed system uses the MPNet-MLP approach from Ian Slackta's run2 (full-30 MAE 0.547, 2nd of 46).

## Usage

**Live app:** https://dibyadg-title-interest-app.hf.space

**Run locally** (requires Python 3.10–3.12, tested on 3.12):

pip install -r requirements.txt
python app.py


The model weights download automatically from Hugging Face on first run.

**Example inputs:**
- "We Found a SECRET UNDERWATER CITY in Minecraft" (youtube) → about 2.76
- "My bananas committed mass suicide" (reddit) → about 3–4
- "Portugal vs. Norway LIVE Stream Free" (article) → model over-predicts; raters gave 1.5

## Documentation

Pipeline: title → MPNet embedding (768-d) + domain one-hot (4-d) → MLP (32 hidden, dropout 0.3, L1 loss) → 3-seed average → clip 1–6.

**Candidate comparison (full-30 MAE):**

| Candidate | MAE | RMSE | Spearman | Practical |
|---|---|---|---|---|
| Roshkrishna run4 (Claude) | 0.538 | 0.657 | 0.756 | paid API |
| Ian run2 (MPNet-MLP) | 0.547 | 0.711 | 0.565 | free, CPU |
| Venkat claude | 0.570 | 0.706 | 0.636 | paid API |
| Our TF-IDF + Ridge | 0.693 | 0.786 | 0.451 | free, CPU |
| ChatGPT zero-shot | 0.944 | 1.182 | 0.175 | manual |

We chose Ian run2: near-best accuracy, free CPU, no API key.

The app validates input: an empty title returns "Please enter a title," a title over 500 characters returns "Title is too long (max 500 characters)," and an invalid source returns "Please choose a domain." No crash paths.

## Repository structure

- `app.py` — Gradio interface (deployed on Hugging Face Spaces)
- `model.py` — loads weights from HF, embeds title, runs MLP ensemble
- `train_model.py` — reproduces training (optional; weights are pre-trained)
- `requirements.txt` — dependencies
- `data/train.csv` — 120 training titles
- `data/test.csv` — 30 test titles (no labels)
- `model_card.md` — model details and metrics
- `predictions_ian_retrained.csv` — the model's predictions on the 30 test titles

## Contributions

- **Dibya Gyawali:** Model selection, app development and deployment, Hugging Face model upload, edge-case testing, and README documentation.
- **Bindu Shahi:** Dataset collection, annotation process, dataset card creation, and Hugging Face dataset upload.
- **Adithi Sunke:** Project proposal, annotation design, and full leaderboard analysis (including the mistake analysis and dataset statistics).
- **Ian Slackta:** MPNet-MLP approach (credited classmate whose model architecture we deployed).
- **Daud Jan:** Domain Median approach (credited classmate whose method is discussed in the analysis).

## Limitations

- Low agreement (Krippendorff's alpha = 0.150, exact agreement 22.9%): "interesting" is subjective; MAE about 0.55 is near the ceiling.
- Hardest titles (DRISHYAM trailer, Portugal vs Norway spam) are not the high-disagreement ones; models fail on genuinely hard titles.
- Trained on single-rater labels, test labels are 6-rater means.
- Domain-level cues only, no persona/platform-specific modeling.

