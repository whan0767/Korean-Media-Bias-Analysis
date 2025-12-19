from lexicon_analyzer import LexiconAnalyzer
from bert_classifier import DeepLearningAnalyzer
import numpy as np
class HybridSentimentEngine:
    def __init__(self, lexicon_path, dl_model_name):
        self.lex_analyzer = LexiconAnalyzer(lexicon_path)
        self.dl_analyzer = DeepLearningAnalyzer(dl_model_name)
        
        # 앙상블 가중치 (Alpha): DL 모델에 더 높은 신뢰도 부여
        self.alpha = 0.7 

    def analyze(self, text):
        # 1. Lexicon Analysis
        lex_score = self.lex_analyzer.get_score(text)
        # Lexicon 점수를 확률 분포 형태로 근사 변환 (앙상블을 위해)
        # 예: 점수가 높을수록 Positive 확률을 높게 설정
        lex_probs = self._score_to_prob(lex_score)
        
        # 2. Deep Learning Analysis
        dl_probs = self.dl_analyzer.predict_proba(text)
        
        # 3. Weighted Ensemble
        final_probs = (self.alpha * dl_probs) + ((1 - self.alpha) * lex_probs)
        pred_idx = np.argmax(final_probs)
        
        # 결과 매핑 (0: Neg, 1: Neu, 2: Pos 가정)
        labels = ["negative", "neutral", "positive"]
        final_label = labels[pred_idx]
        
        return {
            "text": text,
            "final_label": final_label,
            "confidence": float(final_probs[pred_idx]),
            "details": {
                "dl_probs": dl_probs.tolist(),
                "lex_score": lex_score
            }
        }

    def _score_to_prob(self, score):
        """
        Lexicon 점수(-1 ~ 1)를 [Neg, Neu, Pos] 확률로 변환하는 헬퍼 함수
        """
        # 휴리스틱: 점수에 따라 확률 질량을 분배
        if score > 0.1:
            return np.array([0.1, 0.3, 0.6]) # Positive Bias
        elif score < -0.1:
            return np.array([0.6, 0.3, 0.1]) # Negative Bias
        else:
            return np.array([0.2, 0.6, 0.2]) # Neutral