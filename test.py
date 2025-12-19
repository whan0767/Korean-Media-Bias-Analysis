import sys
import os
import torch
import torch.nn.functional as F

from src.models.bert_classifier import DeepLearningAnalyzer

def run_test():
    """
    A simple test function for the DeepLearningAnalyzer (BERT classifier).
    """
    print("--- Testing DeepLearningAnalyzer (BERT classifier) ---")
    
    # 1. Instantiate the analyzer
    bert_analyzer = DeepLearningAnalyzer()
    
    # 2. Define sample texts
    sample_text_positive = "이 영화는 정말 재미있고 감동적입니다."
    sample_text_negative = "너무 지루하고 실망스러운 영화였어요."
    sample_text_neutral = "그냥 평범한 영화인 것 같아요."
    
    # 3. Get the sentiment scores (probabilities)
    texts = [sample_text_positive, sample_text_negative, sample_text_neutral]
    
    for text in texts:
        probs = bert_analyzer.predict_proba(text)[0] # Get probabilities for the first (and only) text
        
        # Assume label mapping: {0: 'negative', 1: 'neutral', 2: 'positive'}
        negative_prob = probs[0]
        neutral_prob = probs[1]
        positive_prob = probs[2]
        
        # Calculate a single sentiment score (e.g., positive_prob - negative_prob)
        sentiment_score = positive_prob - negative_prob
        
        print(f"Text: '{text}'")
        print(f"Probabilities (Neg, Neu, Pos): [{negative_prob:.4f}, {neutral_prob:.4f}, {positive_prob:.4f}]")
        print(f"Calculated Sentiment Score (Pos - Neg): {sentiment_score:.4f}")
        print("-" * 20)

if __name__ == "__main__":
    run_test()