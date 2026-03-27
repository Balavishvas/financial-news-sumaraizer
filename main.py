"""
main.py — End-to-end Financial News Summarizer Pipeline

Demonstrates the full workflow:
  1. Load & preprocess a financial news article (or a dataset sample)
  2. Extractive summarization  (TF-IDF  +  TextRank / Semantic Similarity)
  3. Abstractive summarization (BART via HuggingFace Transformers)
  4. ROUGE evaluation against a reference summary
  5. Side-by-side display of all results

Usage:
    python main.py                             # uses built-in demo article
    python main.py --text "Paste article here" --reference "Paste reference summary"
    python main.py --from_dataset              # loads a sample from CNN/DailyMail
"""

import argparse
import textwrap

from src.data_loader         import load_financial_data, clean_text, preprocess_data
from src.extractive          import tfidf_summarize, TextRankSummarizer
from src.abstractive         import TransformerSummarizer
from src.evaluate_summaries  import evaluate_summaries

# ──────────────────────────────────────────────
# Demo article (embedded so the script runs
# without any external downloads)
# ──────────────────────────────────────────────
DEMO_ARTICLE = """
Apple Inc. reported fourth-quarter fiscal 2023 earnings that surpassed Wall Street
estimates, driven by stronger-than-expected iPhone sales and robust growth in its
high-margin Services segment, which now accounts for over 22% of total revenue.
The Cupertino-based tech giant posted total revenue of $89.5 billion, slightly
below the prior year's $90.1 billion but comfortably beating the $89.28 billion
consensus estimate from analysts surveyed by Bloomberg.
Earnings per share (EPS) came in at $1.46, outperforming the Street's projection
of $1.39 despite ongoing foreign-exchange headwinds.
CEO Tim Cook acknowledged that macroeconomic conditions remain challenging but
highlighted accelerating momentum in emerging markets, particularly India, where
Apple recently opened its first retail stores.
Revenue from the Mac and iPad divisions experienced a notable year-over-year decline
of 7% and 10% respectively, as consumers delayed discretionary hardware purchases
amid elevated inflation and interest rates.
Investors responded favourably to the report, pushing Apple's share price up 2.3%
in after-hours trading to $174.50, lifting the company's market capitalisation to
approximately $2.74 trillion.
CFO Luca Maestri cautioned that currency fluctuations and a challenging supply
environment could weigh on the December quarter outlook, guiding for revenue
in the $89–$93 billion range — broadly in line with analyst expectations.
The company repurchased $21 billion of its own shares during the quarter and
declared a dividend of $0.24 per share payable in November 2023.
""".strip()

DEMO_REFERENCE = (
    "Apple beat Q4 earnings expectations with $89.5 billion in revenue and EPS of $1.46, "
    "driven by iPhone and Services growth. Mac and iPad revenues declined. "
    "The company guided Q1 revenue of $89–$93 billion and repurchased $21 billion in shares."
)


# ──────────────────────────────────────────────
# Pretty-printer helpers
# ──────────────────────────────────────────────
SEP = "─" * 70

def box(title, text, width=70):
    print(f"\n{'━'*width}")
    print(f"  {title}")
    print(f"{'━'*width}")
    for line in textwrap.wrap(text.strip(), width=width - 4):
        print(f"  {line}")


# ──────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────
def run_pipeline(article: str, reference: str,
                 num_sentences: int = 3,
                 model_name: str = "facebook/bart-large-cnn"):

    print(f"\n{'═'*70}")
    print("   FINANCIAL NEWS SUMMARIZER — End-to-End Pipeline")
    print(f"{'═'*70}")

    # ── 0. Clean ────────────────────────────────────────────────────────────
    article = clean_text(article)

    box("📰  ORIGINAL ARTICLE", article)

    # ── 1. Extractive: TF-IDF ───────────────────────────────────────────────
    tfidf_summary = tfidf_summarize(article, num_sentences=num_sentences)
    box(f"📌  EXTRACTIVE SUMMARY — TF-IDF  (top {num_sentences} sentences)", tfidf_summary)

    # ── 2. Extractive: TextRank / Semantic Similarity ───────────────────────
    print(f"\n  ⏳ Building TextRank summarizer (loading sentence-transformer)…")
    textrank = TextRankSummarizer()
    textrank_summary = textrank.summarize(article, num_sentences=num_sentences)
    box(f"🔗  EXTRACTIVE SUMMARY — TextRank / Semantic Sim  (top {num_sentences} sentences)",
        textrank_summary)

    # ── 3. Abstractive: BART ────────────────────────────────────────────────
    print(f"\n  ⏳ Loading abstractive model '{model_name}' (may download on first run)…")
    abs_summarizer = TransformerSummarizer(model_name=model_name)
    abstractive_summary = abs_summarizer.summarize(article,
                                                   max_length=160,
                                                   min_length=50,
                                                   num_beams=4)
    box(f"🤖  ABSTRACTIVE SUMMARY — {model_name}", abstractive_summary)

    # ── 4. Reference ────────────────────────────────────────────────────────
    box("🎯  REFERENCE SUMMARY", reference)

    # ── 5. ROUGE evaluation ─────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  📊  ROUGE EVALUATION")
    print(f"{'─'*70}")
    
    methods = {
        "TF-IDF Extractive":    tfidf_summary,
        "TextRank Extractive":  textrank_summary,
        "BART Abstractive":     abstractive_summary,
    }

    for method_name, summary in methods.items():
        print(f"\n  [{method_name}]")
        evaluate_summaries([summary], [reference])

    print(f"\n{'═'*70}\n")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Financial News Summarizer — end-to-end demo"
    )
    parser.add_argument("--text",         type=str, default=None,
                        help="Raw article text to summarise")
    parser.add_argument("--reference",    type=str, default=None,
                        help="Reference summary for ROUGE evaluation")
    parser.add_argument("--from_dataset", action="store_true",
                        help="Load the first sample from CNN/DailyMail instead of the demo article")
    parser.add_argument("--num_sentences", type=int, default=3,
                        help="Number of sentences for extractive summary")
    parser.add_argument("--model_name",   type=str,
                        default="facebook/bart-large-cnn",
                        help="HuggingFace model for abstractive summarization")
    args = parser.parse_args()

    if args.from_dataset:
        print("Loading sample from CNN/DailyMail dataset …")
        df = load_financial_data()
        df = preprocess_data(df)
        article   = df["cleaned_text"].iloc[0]
        reference = df["cleaned_summary"].iloc[0]
    elif args.text:
        article   = args.text
        reference = args.reference or ""
    else:
        article   = DEMO_ARTICLE
        reference = DEMO_REFERENCE

    run_pipeline(
        article,
        reference,
        num_sentences=args.num_sentences,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
