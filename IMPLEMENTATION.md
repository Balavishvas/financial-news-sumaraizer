# Financial News Summarizer — Implementation Guide

This project is a complete NLP pipeline for summarizing financial news articles. It features three different approaches to summarization:
1. **TF-IDF Extractive:** A classic statistical method that scores sentences based on term frequency and extracts the top ones.
2. **TextRank Extractive:** A graph-based method that uses `sentence-transformers` (`all-MiniLM-L6-v2`) to build a semantic similarity graph and applies the PageRank algorithm to find key sentences.
3. **BART Abstractive:** A state-of-the-art transformer approach using HuggingFace's `facebook/bart-large-cnn` to generate a completely new, fluid briefing.

The pipeline includes **ROUGE scoring** to compare generated summaries against human-written references. 

---

## 🛠 Prerequisites

Ensure you have Python installed (e.g., Python 3.9+). 
The project uses a standard virtual environment to manage dependencies locally.

---

## 🚀 Setup & Installation

If you are starting from scratch or setting up on a new machine, follow these steps:

### 1. Activate the Virtual Environment
Open PowerShell or your terminal in the project directory:
```powershell
# For Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# For macOS/Linux
source venv/bin/activate
```

### 2. Install Dependencies
If you have just cloned the project, install the required packages.
```bash
pip install -r requirements.txt
pip install flask flask-cors  # Required for the web user interface
```
*Note: The first time you run the models, the tokenizer and weights for `all-MiniLM-L6-v2` and `facebook/bart-large-cnn` will be downloaded automatically by HuggingFace.*

---

## 🖥 Running the Beautiful Web Interface

We have built a stunning, dark-mode, animated frontend in Flask where users can easily test all three models simultaneously, see real-time progress via Server-Sent Events, and view ROUGE bar charts.

To launch the web server:
```powershell
python app.py
```
> **Tip:** We recommend running `python -W ignore app.py` to suppress standard HuggingFace terminal warnings so the prompt remains clean.

**Access the Web Interface:**  
Once the server states `Models ready!`, open your browser and navigate to:
👉 **[http://localhost:5000](http://localhost:5000)**

---

## ⌨️ Running the Command-Line Interface (CLI)

If you prefer to run the pipeline purely from the terminal or test different datasets, use `main.py`.

### Run the Default Demo
This runs all three models on an embedded Apple Q4 Earnings demo article.
```powershell
python main.py
```

### Run on Your Own Article & Reference
```powershell
python main.py --text "Your article text here..." --reference "Your reference summary here..."
```

### Additional Arguments
- `--num_sentences 5`: Control how many sentences the extractive methods (TF-IDF and TextRank) produce. (Default is 3).
- `--from_dataset`: Loads the first text from the CNN/DailyMail dataset (acts as a surrogate dataset for demonstration).

---

## 🧠 Fine-Tuning the BART Model

If you obtain a proprietary dataset of financial news and want to fine-tune the abstractive BART model specifically on financial jargon, we have included a fine-tuning script.

Run the script directly via CLI:
```powershell
python src/finetune.py --num_train_epochs 3 --batch_size 4
```
*Fine-tuning will output your newly trained model into the `models/bart-financial` directory.*
