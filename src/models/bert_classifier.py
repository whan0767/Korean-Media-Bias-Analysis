from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
class DeepLearningAnalyzer:
    def __init__(self, model_name="snunlp/KR-FinBert-SC"):
        """
        Hugging Face Pre-trained Model 로드
        KR-FinBert-SC: 금융/경제/뉴스 도메인 특화 감성 분석 모델
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval() # 평가 모드 전환
        
        # 모델 설정(config)에서 id2label 매핑 확인
        # 모델마다 0, 1, 2가 가리키는 감성이 다를 수 있음 (필수 확인)
        self.id2label = self.model.config.id2label
        print(f"Model Loaded: {model_name}")
        print(f"Label Mapping: {self.id2label}")
    def predict_batch(self, texts, batch_size=32):
        """
        [최적화] 여러 문장을 한 번에 처리하여 속도를 높임
        """
        scores = []
        
        # 전체 데이터를 batch_size 단위로 쪼개서 처리
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i : i + batch_size]
            
            # 1. 배치 단위 토크나이징 (Padding을 배치 내에서만 수행하여 효율성 업)
            inputs = self.tokenizer(
                batch_texts, 
                return_tensors="pt", 
                truncation=True, 
                max_length=512, 
                padding=True
            ).to(self.device)
            
            # 2. 배치 단위 추론 (GPU 병렬 연산 활용)
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # 3. 점수 계산 (Positive - Negative)
            logits = outputs.logits
            probs = F.softmax(logits, dim=1).cpu().numpy()
            
            # probs[:, 2]는 Positive, probs[:, 0]는 Negative (순서는 id2label 확인 필요)
            # 여기선 [Neg, Neu, Pos] 순서라고 가정 (KR-FinBert-SC 기본값)
            batch_scores = probs[:, 2] - probs[:, 0]
            scores.extend(batch_scores)
            
        return scores

    def predict_proba_batch(self, texts, batch_size=32):
        """
        [최적화] 여러 문장의 확률 분포를 한 번에 반환
        Return: (N, 3) 형태의 numpy array
        """
        all_probs = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            
            inputs = self.tokenizer(
                batch_texts, 
                return_tensors="pt", 
                truncation=True, 
                max_length=512, 
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            logits = outputs.logits
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            
        return np.concatenate(all_probs, axis=0) if all_probs else np.array([])
    def predict_proba(self, text):
        """
        문장의 감성 확률 분포 반환
        Return: [prob_negative, prob_neutral, prob_positive] 형태의 배열
        """
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512, 
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        logits = outputs.logits
        probs = F.softmax(logits, dim=1).cpu().numpy()
        
        # 주의: 모델의 출력 순서가 [Neg, Neu, Pos]인지 [Neu, Pos, Neg]인지
        # id2label을 통해 확인 후 표준 순서([Neg, Neu, Pos])로 재정렬 필요
        # 여기서는 모델이 일반적인 {0: 'negative', 1: 'neutral', 2: 'positive'}라고 가정
        # 실제 KR-FinBert-SC config 확인 요망. 만약 다르다면 아래 매핑 로직 수정 필요.
        
        return probs