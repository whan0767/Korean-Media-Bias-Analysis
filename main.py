import pandas as pd
import glob
import os
import sys
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import platform
from wordcloud import WordCloud
import networkx as nx
from itertools import combinations
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np
from scipy import stats

# Ensure src/models is in the path
current_dir = os.getcwd()
models_dir = os.path.join(current_dir, "src", "models")
if models_dir not in sys.path:
    sys.path.append(models_dir)

from src.models.hybrid_engine import HybridSentimentEngine


# --- 시각화 폰트 설정 ---
def get_font_path():
    """OS별 한글 폰트 경로 반환"""
    system_name = platform.system()
    if system_name == "Darwin":
        return "/System/Library/Fonts/AppleGothic.ttf"
    elif system_name == "Windows":
        return "C:/Windows/Fonts/malgun.ttf"
    else:
        # Linux (Colab etc) - 나눔글꼴 설치 가정
        # Check common paths
        paths = [
            "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        ]
        for p in paths:
            if os.path.exists(p):
                return p
        return None  # Fallback to default (might not support Korean)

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

    # 1. Load Data or Existing Results
    output_dir = "results"
    data_dir = os.path.join(output_dir, "data")
    fig_dir = os.path.join(output_dir, "figures")
    
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    result_path = os.path.join(data_dir, "analysis_full_result.csv")
    
    if os.path.exists(result_path):
        print(f"--- Found existing result file: {result_path} ---")
        print("Loading results and skipping analysis...")
        target_df = pd.read_csv(result_path)
        
        # 'entities' 컬럼이 문자열("['a', 'b']")로 저장되어 있으므로 리스트로 변환 필요
        # 1. 문자열 그대로 저장된 경우 (e.g. "단어1, 단어2") -> split
        # 2. 리스트 문자열인 경우 (e.g. "['단어1', '단어2']") -> eval (unsafe) or simple parsing
        # 저장할 때 ", ".join(x)를 썼으므로, split(",")으로 복구 가능
        
        # Check format by looking at the first non-empty value
        sample = target_df["entities"].dropna().iloc[0] if not target_df["entities"].dropna().empty else ""
        if sample.startswith("[") and sample.endswith("]"):
             # If it was saved as list string representation (not current logic but for safety)
             import ast
             target_df["entities"] = target_df["entities"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
        else:
             # If saved as "word, word" (current logic)
             target_df["entities"] = target_df["entities"].fillna("").apply(lambda x: [w.strip() for w in str(x).split(",")] if x else [])

        print(f"Loaded {len(target_df)} rows from existing results.")
        
    else:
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

        batch_size = 32
        titles = target_df["title"].tolist()

        for i in tqdm(range(0, len(titles), batch_size)):
            batch_texts = titles[i : i + batch_size]
            try:
                batch_results = engine.analyze_batch(batch_texts)

                for res in batch_results:
                    # 결과 저장
                    sentiments.append(res["final_label"])
                    scores.append(res.get("hybrid_score", 0.0))
                    
                    # 엔티티 추출
                    e_list = [e["word"] for e in res.get("entities", [])]
                    entities_all.append(e_list)

            except Exception as e:
                print(f"Error analyzing batch starting at {i}: {e}")
                # Fallback for failed batch
                for _ in batch_texts:
                    sentiments.append("neutral")
                    scores.append(0.0)
                    entities_all.append([])

        # 결과를 DataFrame에 병합
        target_df["sentiment"] = sentiments
        target_df["score"] = scores
        target_df["entities"] = entities_all

        # 4. Save Raw Results
        os.makedirs(output_dir, exist_ok=True)

        # 저장용 (엔티티 리스트를 문자열로 변환)
        save_df = target_df.copy()
        save_df["entities"] = save_df["entities"].apply(lambda x: ", ".join(x))
        save_df.to_csv(
            result_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"Analysis results saved to {result_path}")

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
        plt.savefig(os.path.join(fig_dir, "task1_issue_ownership.png"))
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
        plt.savefig(os.path.join(fig_dir, "task2_president_sentiment.png"))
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

    plt.savefig(os.path.join(fig_dir, "task3_entity_analysis.png"))
    print("Saved: task3_entity_analysis.png")

    # --- Task 4: Word Cloud Visualization ---
    print("\n--- Generating Word Clouds ---")
    font_path = get_font_path()
    
    if font_path and os.path.exists(font_path):
        for press in press_list:
            press_df = target_df[target_df["press"] == press]
            
            # Positive Word Cloud
            pos_entities = []
            for entities in press_df[press_df["sentiment"] == "positive"]["entities"]:
                pos_entities.extend(entities)
            
            # Negative Word Cloud
            neg_entities = []
            for entities in press_df[press_df["sentiment"] == "negative"]["entities"]:
                neg_entities.extend(entities)
            
            # Filter stopwords
            pos_words = [w for w in pos_entities if len(w) > 1 and w not in stopwords]
            neg_words = [w for w in neg_entities if len(w) > 1 and w not in stopwords]
            
            # Generate and Save Positive WC
            if pos_words:
                wc = WordCloud(
                    font_path=font_path,
                    width=800,
                    height=600,
                    background_color="white",
                    colormap="Greens"
                ).generate_from_frequencies(Counter(pos_words))
                
                plt.figure(figsize=(10, 8))
                plt.imshow(wc, interpolation="bilinear")
                plt.axis("off")
                plt.title(f"[{press}] Positive News WordCloud")
                save_path = os.path.join(fig_dir, f"wordcloud_{press}_positive.png")
                plt.savefig(save_path)
                plt.close()
                print(f"Saved: {save_path}")

            # Generate and Save Negative WC
            if neg_words:
                wc = WordCloud(
                    font_path=font_path,
                    width=800,
                    height=600,
                    background_color="white",
                    colormap="Reds"
                ).generate_from_frequencies(Counter(neg_words))
                
                plt.figure(figsize=(10, 8))
                plt.imshow(wc, interpolation="bilinear")
                plt.axis("off")
                plt.title(f"[{press}] Negative News WordCloud")
                save_path = os.path.join(fig_dir, f"wordcloud_{press}_negative.png")
                plt.savefig(save_path)
                plt.close()
                print(f"Saved: {save_path}")
    else:
        print("Warning: Korean font not found. Skipping Word Cloud generation.")

    # --- Task 5: Word Network Graph ---
    print("\n--- Generating Word Network Graphs ---")
    for press in press_list:
        press_df = target_df[target_df["press"] == press]
        
        # Create edge list from co-occurrences in each title
        edges = []
        node_counts = Counter()
        
        for entities in press_df["entities"]:
            # Filter stopwords
            valid_entities = [w for w in entities if len(w) > 1 and w not in stopwords]
            node_counts.update(valid_entities)
            
            if len(valid_entities) > 1:
                # Sort to ensure undirected edges are consistent
                for combo in combinations(sorted(valid_entities), 2):
                    edges.append(combo)
        
        if not edges:
            continue
            
        # Top 50 nodes
        top_nodes = [node for node, count in node_counts.most_common(50)]
        
        # Filter edges to only include top nodes
        filtered_edges = [edge for edge in edges if edge[0] in top_nodes and edge[1] in top_nodes]
        
        # Build Graph
        G = nx.Graph()
        G.add_nodes_from(top_nodes)
        
        # Count edge weights
        edge_counts = Counter(filtered_edges)
        for edge, weight in edge_counts.items():
            G.add_edge(edge[0], edge[1], weight=weight)
            
        # Visualization
        plt.figure(figsize=(12, 12))
        
        # Node size based on frequency
        node_sizes = [node_counts[node] * 30 for node in G.nodes()]
        
        # Edge width based on weight
        max_weight = max([d['weight'] for u, v, d in G.edges(data=True)]) if G.edges else 1
        edge_widths = [d['weight'] / max_weight * 5 for u, v, d in G.edges(data=True)]
        
        pos = nx.spring_layout(G, k=0.5, iterations=50) # k=distance between nodes
        
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color="skyblue", alpha=0.7)
        nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.5, edge_color="gray")
        nx.draw_networkx_labels(G, pos, font_family=plt.rcParams['font.family'][0], font_size=10)
        
        plt.title(f"[{press}] Entity Co-occurrence Network (Top 50)")
        plt.axis("off")
        
        save_path = os.path.join(fig_dir, f"network_graph_{press}.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Saved: {save_path}")

    # --- Task 6: LDA Topic Modeling & Group Analysis ---
    print("\n--- Performing LDA Topic Modeling ---")
    
    # 1. Prepare Data for LDA (Use entities as features)
    # Filter empty entities
    valid_indices = [i for i, e in enumerate(target_df["entities"]) if len(e) > 0]
    lda_df = target_df.iloc[valid_indices].copy()
    
    # Create document-term matrix
    docs = [" ".join(e) for e in lda_df["entities"]]
    vectorizer = CountVectorizer(max_features=1000, min_df=5, max_df=0.9)
    X = vectorizer.fit_transform(docs)
    feature_names = vectorizer.get_feature_names_out()
    
    # 2. Fit LDA Model
    n_topics = 5
    lda_model = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda_output = lda_model.fit_transform(X)
    
    # Assign Dominant Topic
    lda_df["topic"] = np.argmax(lda_output, axis=1)
    
    # 3. Visualize Topic Keywords
    def plot_top_words(model, feature_names, n_top_words, title):
        fig, axes = plt.subplots(1, 5, figsize=(30, 10), sharex=True)
        axes = axes.flatten()
        for topic_idx, topic in enumerate(model.components_):
            top_features_ind = topic.argsort()[:-n_top_words - 1:-1]
            top_features = [feature_names[i] for i in top_features_ind]
            weights = topic[top_features_ind]

            ax = axes[topic_idx]
            ax.barh(top_features, weights, height=0.7)
            ax.set_title(f'Topic {topic_idx + 1}', fontdict={'fontsize': 20})
            ax.invert_yaxis()
            ax.tick_params(axis='both', which='major', labelsize=15)
            for i in 'top right left'.split():
                ax.spines[i].set_visible(False)
            fig.suptitle(title, fontsize=30)
        
        plt.subplots_adjust(top=0.90, bottom=0.05, wspace=0.90, hspace=0.3)
        save_path = os.path.join(fig_dir, "task6_lda_topic_keywords.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Saved: {save_path}")
        return top_features # Return last topic's features just as placeholder, actual analysis below

    print("Generating Topic Keyword Visualization...")
    plot_top_words(lda_model, feature_names, 10, "Top Keywords per Topic")

    # 4. Visualize Topic Distribution by Press
    topic_counts = lda_df.groupby(['press', 'topic']).size().unstack(fill_value=0)
    topic_ratios = topic_counts.div(topic_counts.sum(axis=1), axis=0) * 100
    
    plt.figure(figsize=(12, 6))
    topic_ratios.plot(kind='bar', stacked=True, alpha=0.8, colormap='tab10')
    plt.title("방송사별 토픽 비중 (Topic Distribution by Press)")
    plt.ylabel("비율 (%)")
    plt.xticks(rotation=0)
    plt.legend(title="Topic", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "task6_topic_distribution.png"))
    plt.close() # Close plot to prevent display issues
    print(f"Saved: {os.path.join(fig_dir, 'task6_topic_distribution.png')}")

    # --- Task 7: Statistical Hypothesis Testing ---
    print("\n--- Performing Statistical Analysis (Chi-Square & ANOVA) ---")
    
    # 1. Chi-Square Test (Independence between Press and Sentiment Label)
    contingency_table = pd.crosstab(target_df['press'], target_df['sentiment'])
    chi2, p_val_chi, dof, expected = stats.chi2_contingency(contingency_table)
    
    chi_result = "Significant" if p_val_chi < 0.05 else "Not Significant"
    
    # 2. ANOVA Test (Difference in Mean Sentiment Score across Press)
    anova_groups = [group['score'].dropna().values for name, group in target_df.groupby('press')]
    f_stat, p_val_anova = stats.f_oneway(*anova_groups)
    
    anova_result = "Significant" if p_val_anova < 0.05 else "Not Significant"

    # --- Task 8: Time Series Analysis ---
    print("\n--- Performing Time Series Analysis ---")
    # Ensure date format
    target_df['date'] = pd.to_datetime(target_df['date'], errors='coerce')
    
    # Filter valid dates (optional: filter by reasonable range if needed)
    ts_df = target_df.dropna(subset=['date'])
    
    if not ts_df.empty:
        # Group by Press and Month
        # Resample requires a datetime index
        monthly_sentiment = ts_df.set_index('date').groupby('press').resample('ME')['score'].mean().unstack(level=0)
        
        plt.figure(figsize=(12, 6))
        monthly_sentiment.plot(marker='o', ax=plt.gca())
        plt.title("월별 방송사 평균 감성 점수 추이 (Monthly Sentiment Trend)")
        plt.ylabel("Average Sentiment Score (-1: Neg, 1: Pos)")
        plt.xlabel("Date")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "task8_monthly_sentiment_trend.png"))
        plt.close()
        print(f"Saved: {os.path.join(fig_dir, 'task8_monthly_sentiment_trend.png')}")

    # 5. Generate Analysis Report
    report_path = "analysis_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 📊 미디어 편향성 심층 분석 보고서 (Deep Media Bias Analysis Report)\n\n")
        
        f.write("## 1. 분석 개요\n")
        f.write(f"- **분석 대상**: {len(target_df)}건의 뉴스 기사 제목\n")
        f.write(f"- **방송사**: {', '.join(press_list)}\n")
        f.write("- **사용 모델**:\n")
        f.write("  - 감성 분석: Hybrid Engine (Lexicon + KR-FinBert-SC)\n")
        f.write("  - 엔티티 추출: NER (Transformer/MeCab)\n")
        f.write("  - 토픽 모델링: LDA\n")
        f.write("  - 통계 분석: Chi-Square, ANOVA\n\n")
        
        f.write("## 2. 통계적 가설 검정 (Statistical Tests)\n")
        f.write("### 2.1 카이제곱 검정 (Chi-Square Test)\n")
        f.write("- **목적**: 방송사와 감성 레이블(긍/부/중립) 간의 독립성 검정\n")
        f.write(f"- **p-value**: {p_val_chi:.4e}\n")
        f.write(f"- **결과**: {chi_result} (p < 0.05 이면 방송사별 감성 분포에 유의미한 차이가 있음)\n\n")
        
        f.write("### 2.2 일원분산분석 (ANOVA)\n")
        f.write("- **목적**: 방송사 간 평균 감성 점수(Sentiment Score)의 차이 검정\n")
        f.write(f"- **p-value**: {p_val_anova:.4e}\n")
        f.write(f"- **결과**: {anova_result} (p < 0.05 이면 방송사별 평균 감성 점수에 유의미한 차이가 있음)\n\n")

        f.write("## 3. 토픽 모델링 분석 결과 (LDA)\n")
        f.write(f"- **설정 토픽 수**: {n_topics}개\n")
        f.write("### 토픽별 주요 키워드\n")
        for topic_idx, topic in enumerate(lda_model.components_):
            top_features_ind = topic.argsort()[:-10 - 1:-1]
            top_features = [feature_names[i] for i in top_features_ind]
            f.write(f"- **Topic {topic_idx + 1}**: {', '.join(top_features)}\n")
            
        f.write("\n### 방송사별 토픽 집중도\n")
        f.write("| 방송사 | 주요 토픽 (비중) |\n")
        f.write("|---|---|\n")
        for press in press_list:
            if press in topic_ratios.index:
                row = topic_ratios.loc[press]
                top_topic = row.idxmax()
                top_ratio = row.max()
                f.write(f"| {press} | Topic {top_topic + 1} ({top_ratio:.1f}%) |\n")
                
        f.write("\n## 4. 시계열 분석 (Time Series)\n")
        f.write("- **분석 내용**: 월별 평균 감성 점수 변화 추적.\n")
        f.write("- **시각화**: `results/figures/task8_monthly_sentiment_trend.png` 참조.\n")
        f.write("- **해석**: 특정 시점에 감성 점수가 급격히 하락하거나 상승하는 경우, 해당 시기의 주요 뉴스 이벤트(예: 선거, 스캔들)와 연관지어 해석 가능.\n\n")

        f.write("## 5. 종합 결론 (Conclusion)\n")
        f.write("- **편향성 유무**: 통계적 검정 결과(ANOVA/Chi-Square)를 통해 방송사 간 보도 태도에 유의미한 차이가 있는지 확인함.\n")
        f.write("- **주제별 차이**: LDA 분석을 통해 방송사마다 집중하는 의제가 다름을 정량적으로 확인 가능.\n")
        f.write("- **심화 제언**: 향후 특정 토픽(예: Topic 1)에 한정한 감성 비교를 수행하면 더 구체적인 편향성 진단이 가능함.\n")
    
    print(f"\nReport generated: {report_path}")

    print("\nAll analysis complete.")


if __name__ == "__main__":
    main()
