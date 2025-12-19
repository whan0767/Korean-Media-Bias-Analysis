import pandas as pd
import glob
import os
import sys
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import platform

# Ensure src/models is in the path
current_dir = os.getcwd()
models_dir = os.path.join(current_dir, "src", "models")
if models_dir not in sys.path:
    sys.path.append(models_dir)

from src.models.hybrid_engine import HybridSentimentEngine


# --- 시각화 폰트 설정 ---
def set_font():
    system_name = platform.system()
    if system_name == "Darwin":
        plt.rc("font", family="AppleGothic")
    elif system_name == "Windows":
        plt.rc("font", family="Malgun Gothic")
    else:
        # Linux (Colab etc) - 나눔글꼴 설치 가정
        plt.rc("font", family="NanumBarunGothic")
    plt.rc("axes", unicode_minus=False)


def main():
    set_font()  # 폰트 설정 적용

    # 1. Load Data
    print("--- 1. Loading Dataset ---")
    dataset_path = "dataset/"
    file_paths = glob.glob(os.path.join(dataset_path, "*_politics_news_*.csv"))

    dfs = []
    for file in file_paths:
        press_name = os.path.basename(file).split("_")[0]
        try:
            df = pd.read_csv(file)
            df["press"] = press_name
            dfs.append(df)
            print(f"Loaded {file} ({len(df)} rows)")
        except Exception as e:
            print(f"Error loading {file}: {e}")

    if not dfs:
        print("No data found in dataset/ matching pattern.")
        return

    full_df = pd.concat(dfs, ignore_index=True)

    # 컬럼명 통일 (날짜, 기사 제목 -> date, title)
    rename_map = {"날짜": "date", "기사 제목": "title", "제목": "title"}
    full_df = full_df.rename(columns=rename_map)

    if "title" not in full_df.columns:
        print("Error: 'title' column not found.")
        print(f"Columns: {full_df.columns}")
        return

    full_df = full_df.dropna(subset=["title"])
    print(f"Total loaded news titles: {len(full_df)}")

    # 2. Initialize Engine
    print("\n--- 2. Initializing Hybrid Sentiment Engine ---")
    engine = HybridSentimentEngine(
        lexicon_path="SentiWord_info.json", dl_model_name="snunlp/KR-FinBert-SC"
    )

    # 3. Analyze (Full Data)
    # 전체 데이터를 분석합니다. 시간이 너무 오래 걸리면 .head(100) 등으로 조절하세요.
    target_df = full_df.copy()  # .head(1000) 테스트 시 주석 해제

    print(f"\n--- 3. Analyzing {len(target_df)} titles ---")

    sentiments = []
    scores = []
    entities_all = []

    for text in tqdm(target_df["title"]):
        try:
            res = engine.analyze(text)

            # 결과 저장
            sentiments.append(res["final_label"])
            scores.append(
                res.get("hybrid_score", 0.0)
            )  # engine에서 점수도 반환한다고 가정

            # 엔티티 추출 (리스트 형태)
            # engine 반환값: [{'word': '단어', 'tag': 'NNG'...}, ...]
            e_list = [e["word"] for e in res.get("entities", [])]
            entities_all.append(e_list)

        except Exception as e:
            print(f"Error analyzing '{text}': {e}")
            sentiments.append("neutral")
            scores.append(0.0)
            entities_all.append([])

    # 결과를 DataFrame에 병합
    target_df["sentiment"] = sentiments
    target_df["score"] = scores
    target_df["entities"] = entities_all

    # 4. Save Raw Results
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    # 저장용 (엔티티 리스트를 문자열로 변환)
    save_df = target_df.copy()
    save_df["entities"] = save_df["entities"].apply(lambda x: ", ".join(x))
    save_df.to_csv(
        os.path.join(output_dir, "analysis_full_result.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print(f"Analysis results saved to {output_dir}/analysis_full_result.csv")

    # =================================================================
    # 5. 심화 분석 및 시각화 (Business Logic)
    # =================================================================
    print("\n--- 4. Performing Advanced Tasks & Visualization ---")

    # --- Task 1: 이슈 소유권 (Issue Ownership) 분석 ---
    # 그룹 키워드 정의
    group_a_kw = [
        "체코",
        "원전",
        "수출",
        "반도체",
        "한동훈",
        "금투세",
        "성과",
        "회복",
        "타결",
    ]
    group_b_kw = [
        "김건희",
        "특검",
        "명품백",
        "채해병",
        "의료",
        "응급실",
        "거부권",
        "독단",
        "의혹",
        "규탄",
    ]

    def categorize_issue(text):
        if any(k in text for k in group_a_kw):
            return "Group A(여당우위)"
        if any(k in text for k in group_b_kw):
            return "Group B(야당견제)"
        return "Other"

    target_df["issue_group"] = target_df["title"].apply(categorize_issue)

    # 시각화 1: 이슈 그룹 비중
    filtered_issue = target_df[target_df["issue_group"] != "Other"]
    if not filtered_issue.empty:
        counts = (
            filtered_issue.groupby(["press", "issue_group"])
            .size()
            .unstack(fill_value=0)
        )
        ratios = counts.div(counts.sum(axis=1), axis=0) * 100

        plt.figure(figsize=(10, 6))
        ratios.plot(kind="bar", stacked=True, color=["#1f77b4", "#d62728"], alpha=0.8)
        plt.title("방송사별 이슈 소유권 점유율 (Group A vs Group B)")
        plt.ylabel("비율 (%)")
        plt.xticks(rotation=0)
        plt.legend(bbox_to_anchor=(1.05, 1))
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "task1_issue_ownership.png"))
        print("Saved: task1_issue_ownership.png")

    # --- Task 2: 대통령 타겟 감성 분석 ---
    target_kw = ["대통령", "윤석열", "용산", "대통령실"]
    mask = target_df["title"].apply(lambda x: any(k in x for k in target_kw))
    pres_df = target_df[mask]

    if not pres_df.empty:
        s_counts = pres_df.groupby(["press", "sentiment"]).size().unstack(fill_value=0)
        # 컬럼 순서 고정 (negative -> neutral -> positive)
        for col in ["negative", "neutral", "positive"]:
            if col not in s_counts.columns:
                s_counts[col] = 0
        s_counts = s_counts[["negative", "neutral", "positive"]]

        s_ratios = s_counts.div(s_counts.sum(axis=1), axis=0) * 100

        plt.figure(figsize=(10, 6))
        s_ratios.plot(
            kind="bar",
            stacked=False,
            color=["#ff9999", "#d3d3d3", "#99ff99"],
            edgecolor="black",
        )
        plt.title("대통령 관련 보도 논조 분석")
        plt.ylabel("비율 (%)")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "task2_president_sentiment.png"))
        print("Saved: task2_president_sentiment.png")

    # --- Task 3: 그룹별 엔티티 차이 분석 (Top Keywords) ---
    # 방송사별 Positive vs Negative 주요 키워드 추출
    press_list = target_df["press"].unique()

    fig, axes = plt.subplots(len(press_list), 2, figsize=(15, 5 * len(press_list)))
    plt.subplots_adjust(hspace=0.4)

    # axes가 1차원일 경우(방송사가 1개일 때) 처리
    if len(press_list) == 1:
        axes = [axes]

    for i, press in enumerate(press_list):
        press_df = target_df[target_df["press"] == press]

        # 긍정 기사 내 엔티티 집계
        pos_entities = []
        for entities in press_df[press_df["sentiment"] == "positive"]["entities"]:
            pos_entities.extend(entities)

        # 부정 기사 내 엔티티 집계
        neg_entities = []
        for entities in press_df[press_df["sentiment"] == "negative"]["entities"]:
            neg_entities.extend(entities)

        # 불용어(분석에 무의미한 단어) 제거
        stopwords = ["뉴스", "속보", "종합", "영상", "오늘", "논평"]
        pos_counts = Counter(
            [w for w in pos_entities if len(w) > 1 and w not in stopwords]
        ).most_common(10)
        neg_counts = Counter(
            [w for w in neg_entities if len(w) > 1 and w not in stopwords]
        ).most_common(10)

        # 긍정 차트 (왼쪽)
        ax_pos = axes[i][0]
        if pos_counts:
            words, counts = zip(*pos_counts)
            sns.barplot(x=list(counts), y=list(words), ax=ax_pos, palette="Greens_r")
        ax_pos.set_title(f"[{press}] Positive News Keywords")

        # 부정 차트 (오른쪽)
        ax_neg = axes[i][1]
        if neg_counts:
            words, counts = zip(*neg_counts)
            sns.barplot(x=list(counts), y=list(words), ax=ax_neg, palette="Reds_r")
        ax_neg.set_title(f"[{press}] Negative News Keywords")

    plt.savefig(os.path.join(output_dir, "task3_entity_analysis.png"))
    print("Saved: task3_entity_analysis.png")

    print("\nAll analysis complete.")


if __name__ == "__main__":
    main()
