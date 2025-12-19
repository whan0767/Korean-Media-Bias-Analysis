import json
from mecab import MeCab
import pandas as pd
import os
class LexiconAnalyzer:
    def __init__(self, lexicon_filename='SentiWord_info.json'):
        """
        KNU 한국어 감성사전(SentiLex) 로드
        lexicon_path: JSON 파일 경로 (각 요소: {"word": "단어", "polarity": "극성"})
        """
        try:
            # Construct the absolute path to the lexicon file
            dir_path = os.path.dirname(os.path.realpath(__file__))
            lexicon_path = os.path.join(dir_path, lexicon_filename)
            
            with open(lexicon_path, 'r', encoding='utf-8') as f:
                lexicon_data = json.load(f)
            
            self.lex_dict = {item['word']: int(item['polarity']) for item in lexicon_data}
        except FileNotFoundError:
            print(f"Lexicon file not found at {lexicon_path}. Please check the path.")
            self.lex_dict = {}
        except json.JSONDecodeError:
            print(f"Error decoding JSON from {lexicon_path}. Please check the file format.")
            self.lex_dict = {}
            
        self.tokenizer = MeCab() # 형태소 분석기 초기화

    def get_score(self, text):
        """
        텍스트의 감성 점수 계산 (단어 매칭 합산 방식)
        """
        # 형태소 단위로 분리하여 매칭 확률을 높임
        tokens = self.tokenizer.morphs(text)
        score = 0
        hit_count = 0
        
        for token in tokens:
            if token in self.lex_dict:
                score += self.lex_dict[token]
                hit_count += 1
        
        # 정규화 로직: 점수 범위를 -1 ~ 1 사이로 조정 (단순 합산의 발산 방지)
        # 문장의 길이(토큰 수)보다는 매칭된 감성 단어 수로 나누는 것이 합리적일 수 있음
        if hit_count > 0:
            normalized_score = score / (hit_count + 1e-5) # 0으로 나누기 방지
            # 클리핑: -1 ~ 1 범위 강제
            return max(min(normalized_score, 1.0), -1.0)
        else:
            return 0.0