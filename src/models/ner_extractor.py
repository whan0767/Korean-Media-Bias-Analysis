from transformers import pipeline
import torch


class EntityExtractor:
    def __init__(self, model_name="klue/roberta-large-klue-ner"):
        # Hugging Face Pipeline 활용 (간편한 추론)
        self.ner_pipeline = pipeline(
            "ner", 
            model=model_name, 
            tokenizer=model_name, 
            device=0 if torch.cuda.is_available() else -1,
            aggregation_strategy="simple" # B-Tag, I-Tag 자동 병합
        )
        
    def extract_targets(self, text, target_keywords):
        """
        텍스트에서 인물(PS), 기관(OG)을 추출하고, 
        관심 대상(target_keywords)과 일치하는지 확인
        """
        entities = self.ner_pipeline(text)
        detected_targets = []
        
        for entity in entities:
            # entity_group이 'PS'(Person) 또는 'OG'(Organization)인 경우
            if entity['entity_group'] in ['PS', 'OG']:
                word = entity['word']
                # 관심 키워드(예: 윤석열, 이재명, 국민의힘) 포함 여부 확인
                for keyword in target_keywords:
                    if keyword in word:
                        detected_targets.append(keyword)
                        
        return list(set(detected_targets)) # 중복 제거