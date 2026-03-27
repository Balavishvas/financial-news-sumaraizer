"""
app.py — Flask Web Server for Financial News Summarizer
Run:  python app.py
Then open: http://localhost:5000
"""

import json
import time
import warnings
warnings.filterwarnings("ignore")

from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from flask_cors import CORS

# ── Pre-load NLP models at startup so requests are fast ──────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import clean_text
from src.extractive import tfidf_summarize, TextRankSummarizer
from src.abstractive import TransformerSummarizer
from src.evaluate_summaries import evaluate_summaries

app = Flask(__name__)
CORS(app)

# Global model cache
_textrank = None
_bart     = None

def get_textrank():
    global _textrank
    if _textrank is None:
        _textrank = TextRankSummarizer()
    return _textrank

def get_bart(model_name="facebook/bart-large-cnn"):
    global _bart
    if _bart is None:
        _bart = TransformerSummarizer(model_name=model_name)
    return _bart


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/summarize", methods=["POST"])
def summarize():
    """
    POST JSON body:
        { "article": "...", "reference": "...", "num_sentences": 3 }
    Returns JSON with all summaries + ROUGE scores.
    Uses Server-Sent Events for real-time progress streaming.
    """
    data         = request.get_json(force=True)
    article_raw  = data.get("article", "").strip()
    reference    = data.get("reference", "").strip()
    num_sents    = int(data.get("num_sentences", 3))

    if not article_raw:
        return jsonify({"error": "Article text is required."}), 400

    def generate():
        def send(event, payload):
            yield f"event: {event}\ndata: {json.dumps(payload)}\n\n"

        try:
            # ── Step 0: clean ────────────────────────────────────────────
            yield from send("progress", {"step": 1, "message": "Cleaning and preprocessing text…"})
            article = clean_text(article_raw)
            time.sleep(0.2)

            # ── Step 1: TF-IDF ───────────────────────────────────────────
            yield from send("progress", {"step": 2, "message": "Running TF-IDF extractive summarization…"})
            tfidf_summary = tfidf_summarize(article, num_sentences=num_sents)
            time.sleep(0.2)

            # ── Step 2: TextRank ─────────────────────────────────────────
            yield from send("progress", {"step": 3, "message": "Running TextRank (semantic similarity) summarization…"})
            textrank_summary = get_textrank().summarize(article, num_sentences=num_sents)
            time.sleep(0.2)

            # ── Step 3: BART abstractive ─────────────────────────────────
            yield from send("progress", {"step": 4, "message": "Generating abstractive summary with BART (this may take a moment)…"})
            bart_summary = get_bart().summarize(article, max_length=160, min_length=50, num_beams=4)

            # ── Step 4: ROUGE evaluation ─────────────────────────────────
            rouge_scores = {}
            if reference:
                yield from send("progress", {"step": 5, "message": "Computing ROUGE evaluation scores…"})
                for name, summary in [
                    ("tfidf", tfidf_summary),
                    ("textrank", textrank_summary),
                    ("bart", bart_summary),
                ]:
                    import evaluate as hf_evaluate
                    rouge = hf_evaluate.load("rouge")
                    res   = rouge.compute(predictions=[summary], references=[reference])
                    rouge_scores[name] = {k: round(v, 4) for k, v in res.items()}

            # ── Done ─────────────────────────────────────────────────────
            yield from send("done", {
                "article":  article,
                "summaries": {
                    "tfidf":    tfidf_summary,
                    "textrank": textrank_summary,
                    "bart":     bart_summary,
                },
                "rouge": rouge_scores,
                "has_reference": bool(reference),
            })

        except Exception as e:
            yield from send("error", {"message": str(e)})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀  Financial News Summarizer — Web Server")
    print("   Pre-loading NLP models…")
    get_textrank()
    get_bart()
    print("   ✅  Models ready!")
    print("   🌐  Open http://localhost:5000 in your browser\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
