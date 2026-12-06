"""Gradio app: predict how interesting a content title is (1-6)."""
import gradio as gr
from src.model import load_model, predict

MODELS, MU, K = load_model()

EXAMPLES = [
    ["We Found a SECRET UNDERWATER CITY in Minecraft", "youtube"],
    ["My bananas committed mass suicide", "reddit"],
    ["How to watch Titans vs Ravens: NFL, live stream, TV channel", "article"],
    ["The lost art of rhetoric, from a 2x debate world champion", "podcast"],
]

LABELS = [(1, 2, "Not interesting"), (2, 3, "Slightly interesting"),
          (3, 4, "Moderately interesting"), (4, 5, "Interesting"),
          (5, 6.01, "Very interesting")]


def label_for(score):
    for lo, hi, name in LABELS:
        if lo <= score < hi:
            return name
    return "Very interesting"


def run(title, domain):
    if not title or not title.strip():
        return "Please enter a title.", "", ""
    if len(title) > 500:
        return "Title is too long (max 500 characters).", "", ""
    if domain not in ("youtube", "reddit", "article", "podcast"):
        return "Please choose a domain.", "", ""
    final, seeds = predict(MODELS, MU, K, title, domain)
    label = label_for(final)
    spread = " | ".join(f"{s:.2f}" for s in seeds)
    note = (f"Predicted interest: {final:.2f} / 6 ({label}). "
            f"Three-seed predictions: {spread}. "
            f"This model embeds the title with all-mpnet-base-v2 and passes it "
            f"through a small MLP ensemble. Test labels are means of six raters, "
            f"so predictions tend toward the middle of the 1-6 scale.")
    return f"{final:.2f} / 6 — {label}", f"Seed predictions: {spread}", note


demo = gr.Interface(
    fn=run,
    inputs=[gr.Textbox(label="Content title", lines=2, placeholder="Enter a title..."),
            gr.Dropdown(["youtube", "reddit", "article", "podcast"],
                        label="Where is this from?", value="youtube")],
    outputs=[gr.Textbox(label="Predicted interest"),
             gr.Textbox(label="Seed spread"),
             gr.Textbox(label="What this means")],
    title="What Makes a Title Interesting?",
    description=("Predicts how interesting a content title is (1-6). "
                 "Model: MPNet embeddings + MLP (Ian Slackta, ARI 510 Phase 2b run2)."),
    examples=EXAMPLES,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=8080)