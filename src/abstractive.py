import torch
from transformers import BartTokenizer, BartForConditionalGeneration
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class TransformerSummarizer:
    def __init__(self, model_name="facebook/bart-large-cnn"):
        """
        Initialize the abstractive summarizer with a pre-trained or fine-tuned model.
        # facebook/bart-large-cnn is standard, but you could use a finance-specific model
        # if available (e.g. human-centered-summarization/financial-summarization-pegasus)
        """
        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model '{model_name}' on {self.device}...")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")

    def summarize(self, text, max_length=150, min_length=50, num_beams=4):
        """
        Generate an abstractive summary.
        """
        if not text or len(text.strip()) == 0:
            return ""

        # Prepare input
        inputs = self.tokenizer(
            text,
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        # Generate output
        # Setting length_penalty > 1.0 encourages longer summaries, < 1.0 encourages shorter summaries
        summary_ids = self.model.generate(
            **inputs,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            early_stopping=True,
            length_penalty=2.0
        )

        # Decode output
        summary = self.tokenizer.batch_decode(summary_ids, skip_special_tokens=True)
        return summary[0]

if __name__ == "__main__":
    # Same sample financial text used for extractive
    text = """
    Apple Inc. reported fourth-quarter earnings that surpassed Wall Street estimates, driven by strong iPhone sales and robust growth in its Services segment.
    The tech giant posted a revenue of $89.5 billion, slightly down from last year but beating the $89.28 billion expected by analysts.
    Earnings per share came in at $1.46, higher than the projected $1.39.
    CEO Tim Cook highlighted that while macroeconomic conditions remain challenging, the company is seeing strength in emerging markets.
    However, revenue from the Mac and iPad divisions experienced a significant year-over-year decline.
    Investors reacted positively to the news, pushing Apple stock up by 2% in after-hours trading.
    CFO Luca Maestri warned that foreign exchange headwinds could impact the December quarter's performance.
    """
    
    # Let's try PEGASUS on financial data (placeholder for demonstration, using popular pre-trained)
    # Another good option for pure finance is "human-centered-summarization/financial-summarization-pegasus"
    # Here we demo with standard BART
    summarizer = TransformerSummarizer(model_name="facebook/bart-large-cnn")
    
    print("\n--- Original Text ---")
    print(text.strip())
    
    print("\n--- Abstractive Summary (BART) ---")
    summary = summarizer.summarize(text)
    print(summary)
