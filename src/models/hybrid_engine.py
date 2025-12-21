from .lexicon_analyzer import LexiconAnalyzer
from .bert_classifier import DeepLearningAnalyzer
from .ner_extractor import EntityExtractor
import numpy as np


class HybridSentimentEngine:
    def __init__(self, lexicon_path, dl_model_name):
        self.lex_analyzer = LexiconAnalyzer(lexicon_path)
        self.dl_analyzer = DeepLearningAnalyzer(dl_model_name)
        self.ner_extractor = EntityExtractor()

        # 앙상블 가중치 (Alpha): DL 모델에 더 높은 신뢰도 부여
        self.alpha = 0.7

    def analyze(self, text):
        # 1. Lexicon Analysis
        lex_score = self.lex_analyzer.get_score(text)
        # Lexicon 점수를 확률 분포 형태로 근사 변환 (앙상블을 위해)
        # 예: 점수가 높을수록 Positive 확률을 높게 설정
        lex_probs = self._score_to_prob(lex_score)

        # 2. Deep Learning Analysis
        dl_probs = self.dl_analyzer.predict_proba(text)[0]

        # 3. Weighted Ensemble
        final_probs = (self.alpha * dl_probs) + ((1 - self.alpha) * lex_probs)
        pred_idx = np.argmax(final_probs)

        # 결과 매핑 (0: Neg, 1: Neu, 2: Pos 가정)
        labels = ["negative", "neutral", "positive"]
        final_label = labels[pred_idx]

        # 4. Entity Extraction
        entities = self.ner_extractor.get_entities(text)

        return {
            "text": text,
            "final_label": final_label,
            "hybrid_score": float(np.dot(final_probs, np.array([-1, 0, 1]))),  # Add hybrid_score
            "confidence": float(final_probs[pred_idx]),
            "entities": entities,
            "details": {"dl_probs": dl_probs.tolist(), "lex_score": lex_score},
        }

    def analyze_batch(self, texts):
        """
        [최적화] 여러 텍스트를 한 번에 분석
        """
        # 1. Lexicon Analysis
        lex_scores = [self.lex_analyzer.get_score(t) for t in texts]
        lex_probs = np.array([self._score_to_prob(s) for s in lex_scores])

        # 2. Deep Learning Analysis (Batch)
        dl_probs = self.dl_analyzer.predict_proba_batch(texts)

        # 3. Weighted Ensemble
        # dl_probs might be empty if texts is empty
        if len(dl_probs) == 0:
            return []

        final_probs = (self.alpha * dl_probs) + ((1 - self.alpha) * lex_probs)
        pred_idxs = np.argmax(final_probs, axis=1)

        labels_map = ["negative", "neutral", "positive"]
        final_labels = [labels_map[idx] for idx in pred_idxs]
        
        # Hybrid Scores (-1, 0, 1 dot product)
        hybrid_scores = np.dot(final_probs, np.array([-1, 0, 1]))

        # 4. Entity Extraction (Batch)
        entities_batch = self.ner_extractor.get_entities_batch(texts)

        results = []
        for i, text in enumerate(texts):
            results.append({
                "text": text,
                "final_label": final_labels[i],
                "hybrid_score": float(hybrid_scores[i]),
                "confidence": float(final_probs[i][pred_idxs[i]]),
                "entities": entities_batch[i],
                "details": {"dl_probs": dl_probs[i].tolist(), "lex_score": lex_scores[i]},
            })
        
        return results

    def _score_to_prob(self, score):
        """
        Lexicon 점수(-1 ~ 1)를 [Neg, Neu, Pos] 확률로 변환하는 헬퍼 함수
        """
        # 휴리스틱: 점수에 따라 확률 질량을 분배
        if score > 0.1:
            return np.array([0.1, 0.3, 0.6])  # Positive Bias
        elif score < -0.1:
            return np.array([0.6, 0.3, 0.1])  # Negative Bias
        else:
            return np.array([0.2, 0.6, 0.2])  # Neutral
