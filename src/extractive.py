import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer, util
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
stop_words = stopwords.words('english')

def tfidf_summarize(text, num_sentences=3):
    """
    Summarize text using TF-IDF sentence scoring.
    """
    sentences = sent_tokenize(text)
    if not sentences or len(sentences) <= num_sentences:
        return text

    vectorizer = TfidfVectorizer(stop_words=stop_words)
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
        sentence_scores = tfidf_matrix.sum(axis=1).A1
        
        # Rank by index, preserving original sentence order
        ranked_indices = sentence_scores.argsort()[-num_sentences:][::-1]
        ranked_indices.sort()
        
        summary = " ".join([sentences[i] for i in ranked_indices])
        return summary
    except Exception as e:
        print(f"Error in TF-IDF summarization: {e}")
        return text

class TextRankSummarizer:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        # Using a fast, lightweight SentenceTransformer model
        self.model = SentenceTransformer(model_name)

    def summarize(self, text, num_sentences=3):
        """
        Summarize text using semantic similarity (cosine similarity between sentence embeddings)
        and Google's PageRank algorithm (TextRank).
        """
        sentences = sent_tokenize(text)
        if not sentences or len(sentences) <= num_sentences:
            return text

        # Compute embeddings for all sentences
        embeddings = self.model.encode(sentences)

        # Compute similarity matrix using cosine similarity
        sim_matrix = np.zeros([len(sentences), len(sentences)])
        for i in range(len(sentences)):
            for j in range(len(sentences)):
                if i != j:
                    sim_matrix[i][j] = util.cos_sim(embeddings[i], embeddings[j]).item()

        # Build graph and apply PageRank
        nx_graph = nx.from_numpy_array(sim_matrix)
        scores = nx.pagerank(nx_graph)

        # Sort and select top sentences
        ranked_sentences = sorted(((scores[i], s, i) for i, s in enumerate(sentences)), reverse=True)
        
        # Extract the original index to sort chronologically
        top_indices = sorted([i for _, _, i in ranked_sentences[:num_sentences]])
        
        summary = " ".join([sentences[i] for i in top_indices])
        return summary

if __name__ == '__main__':
    # Sample financial text
    text = """
    Apple Inc. reported fourth-quarter earnings that surpassed Wall Street estimates, driven by strong iPhone sales and robust growth in its Services segment.
    The tech giant posted a revenue of $89.5 billion, slightly down from last year but beating the $89.28 billion expected by analysts.
    Earnings per share came in at $1.46, higher than the projected $1.39.
    CEO Tim Cook highlighted that while macroeconomic conditions remain challenging, the company is seeing strength in emerging markets.
    However, revenue from the Mac and iPad divisions experienced a significant year-over-year decline.
    Investors reacted positively to the news, pushing Apple stock up by 2% in after-hours trading.
    CFO Luca Maestri warned that foreign exchange headwinds could impact the December quarter's performance.
    """
    
    print("--- Original Text ---")
    print(text.strip())
    
    print("\n--- TF-IDF Summary ---")
    print(tfidf_summarize(text, num_sentences=2))
    
    print("\n--- TextRank (Semantic Similarity) Summary ---")
    summarizer = TextRankSummarizer()
    print(summarizer.summarize(text, num_sentences=2))
