import evaluate

def evaluate_summaries(predictions, references):
    """
    Evaluate summaries using ROUGE metrics.
    
    predictions: list of generated summaries
    references: list of ground truth summaries
    """
    print("Loading ROUGE metric...")
    rouge = evaluate.load('rouge')
    
    print("Computing metrics...")
    results = rouge.compute(predictions=predictions, references=references)
    
    print("\n--- Evaluation Results ---")
    print(f"ROUGE-1: {results['rouge1']:.4f}")
    print(f"ROUGE-2: {results['rouge2']:.4f}")
    print(f"ROUGE-L: {results['rougeL']:.4f}")
    
    return results

if __name__ == "__main__":
    # Sample Test
    predictions = ["Apple reported strong earnings, beating expectations, but iPad sales dropped."]
    references = ["Apple's latest earnings surpassed Wall Street estimates despite a decline in iPad revenue."]
    
    evaluate_summaries(predictions, references)
