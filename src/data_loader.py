import pandas as pd
from datasets import load_dataset
import nltk
from nltk.tokenize import sent_tokenize
import re

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def load_financial_data(dataset_name="financial_phrasebank", subset="sentences_allagree"):
    """
    Loads a financial dataset. For summarization, we typically need document-summary pairs.
    Since financial_phrasebank is mostly for sentiment, let's use a standard summarization
    dataset or a placeholder to demonstrate the pipeline, as public financial summarization
    datasets are scarce.
    """
    print(f"Loading dataset: {dataset_name}...")
    try:
        # Note: CNN/DailyMail is used here as a placeholder for a large summarization corpus.
        # In a real scenario, you'd load proprietary financial data or scraped financial news.
        # Here we'll just demonstrate loading a generic summarization dataset if a specific
        # financial one isn't readily available for this demo, or we can use a small custom one.
        
        # Let's try to load a known summarization dataset for demonstration
        dataset = load_dataset("cnn_dailymail", '3.0.0', split='train[:1%]') # Just a subset for speed
        df = pd.DataFrame(dataset)
        print(f"Loaded {len(df)} records.")
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return pd.DataFrame()

def clean_text(text):
    """
    Cleans the input text by removing HTML tags and extra whitespace,
    while carefully preserving numbers and financial jargon.
    """
    if not isinstance(text, str):
        return ""
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_data(df, text_col='article', summary_col='highlights'):
    """
    Preprocesses the dataframe by cleaning text and tokenizing into sentences.
    """
    print("Preprocessing data...")
    if df.empty:
         return df
         
    # Clean text and summaries
    df['cleaned_text'] = df[text_col].apply(clean_text)
    df['cleaned_summary'] = df[summary_col].apply(clean_text)
    
    # Tokenize text into sentences (useful for extractive summarization)
    df['sentences'] = df['cleaned_text'].apply(sent_tokenize)
    
    print("Preprocessing complete.")
    return df

if __name__ == "__main__":
    # Example usage
    df = load_financial_data()
    if not df.empty:
        df_processed = preprocess_data(df)
        print("Sample Processed Article:")
        print(df_processed['cleaned_text'].iloc[0][:500] + "...")
        print("\nSample Sentences:")
        print(df_processed['sentences'].iloc[0][:3])
