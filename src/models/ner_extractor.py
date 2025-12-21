from transformers import pipeline
import torch
from mecab import MeCab


class EntityExtractor:
    def __init__(self, model_name="naver-clova-ix/kobert-base-v1-ner"):
        # Hugging Face Pipeline 활용 (간편한 추론)
        self.tokenizer = MeCab()
        try:
            self.ner_pipeline = pipeline(
                "ner",
                model=model_name,
                tokenizer=model_name,
                device=0 if torch.cuda.is_available() else -1,
                aggregation_strategy="simple",  # B-Tag, I-Tag 자동 병합
            )
        except Exception as e:
            print(f"Warning: Failed to load NER model {model_name}: {e}")
            print("Falling back to MeCab-based noun extraction.")
            self.ner_pipeline = None

    def extract_targets(self, text, target_keywords):
        """
        텍스트에서 인물(PS), 기관(OG)을 추출하고,
        관심 대상(target_keywords)과 일치하는지 확인
        """
        if self.ner_pipeline:
            entities = self.ner_pipeline(text)
            detected_targets = []
            for entity in entities:
                if entity["entity_group"] in ["PS", "OG"]:
                    word = entity["word"]
                    for keyword in target_keywords:
                        if keyword in word:
                            detected_targets.append(keyword)
            return list(set(detected_targets))
        else:
            # Fallback using MeCab
            nouns = self.tokenizer.nouns(text)
            return [n for n in nouns if n in target_keywords]

    def get_entities(self, text):
        """
        텍스트에서 모든 엔티티를 추출하여 리스트로 반환
        """
        if self.ner_pipeline:
            entities = self.ner_pipeline(text)
            return [{"word": e["word"], "tag": e["entity_group"]} for e in entities]
        else:
            # Fallback: Extract nouns as entities
            nouns = self.tokenizer.nouns(text)
            return [{"word": n, "tag": "NOUN"} for n in nouns]

    def get_entities_batch(self, texts):
        """
        [최적화] 여러 문장에서 엔티티를 추출하여 리스트의 리스트로 반환
        """
        if self.ner_pipeline:
            # Pipeline can handle list of texts
            # However, for very large lists, it might be better to chunk it, but pipeline handles batch_size param if passed.
            # Here we assume texts is a manageable batch or pipeline handles it.
            batch_results = self.ner_pipeline(texts)
            results = []
            for entities in batch_results:
                 results.append([{"word": e["word"], "tag": e["entity_group"]} for e in entities])
            return results
        else:
            # Fallback: Extract nouns for each text
            return [[{"word": n, "tag": "NOUN"} for n in self.tokenizer.nouns(t)] for t in texts]
