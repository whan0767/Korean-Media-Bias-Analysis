import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import ast
import platform
import os
import re
from collections import Counter
from itertools import combinations
from networkx.algorithms import community


# 1. 폰트 설정
def set_font():
    system = platform.system()
    if system == "Darwin":
        plt.rc("font", family="AppleGothic")
    elif system == "Windows":
        plt.rc("font", family="Malgun Gothic")
    else:
        plt.rc("font", family="NanumBarunGothic")
    plt.rc("axes", unicode_minus=False)


set_font()

# 2. 데이터 로드
file_path = "results/data/analysis_full_result.csv"
if not os.path.exists(file_path):
    print(f"❌ 파일이 없습니다: {file_path}")
    # 더미 데이터 (파일 없을 때용)
    df = pd.DataFrame(
        {
            "press": ["MBC"] * 50 + ["KBS"] * 50,
            "title": [
                "윤석열 대통령 김건희 특검 거부권 행사",
                "이재명 대표 민생 회복 지원금 추진",
            ]
            * 50,
            "entities": [
                str(["윤석열", "김건희", "특검"]),
                str(["이재명", "민생", "지원"]),
            ]
            * 50,
        }
    )
else:
    df = pd.read_csv(file_path)
    # 결측치 제거
    df = df.dropna(subset=["title"])


# 3. 데이터 복구 로직 (가장 중요!)
def get_entities_safe(row):
    # 1순위: entities 컬럼 파싱 시도
    try:
        if isinstance(row["entities"], str):
            ents = ast.literal_eval(row["entities"])
            if len(ents) > 0:
                return ents
    except:
        pass

    # 2순위: 실패했거나 비어있으면 'title'에서 직접 추출 (비상 대책)
    # 명사만 뽑기 위해 간단한 정규식 사용 (2글자 이상)
    words = re.findall(r"[가-힣]{2,}", str(row["title"]))
    # 불용어 제거
    stop_words = ["종합", "속보", "단독", "영상", "뉴스", "오늘", "논평"]
    return [w for w in words if w not in stop_words]


# entities 컬럼 재생성
print("🔄 데이터 전처리 중...")
df["entities_fixed"] = df.apply(get_entities_safe, axis=1)

# 데이터 확인
print(f"데이터 샘플: {df['entities_fixed'].iloc[0]}")

# 4. 그래프 생성 로직 (유연한 필터링)
REMOVE_NODES = ["대통령", "이재명", "뉴스", "속보"]


def build_flexible_graph(df_press, top_n=50):
    # 1차 시도: 대통령 제외하고 그려보기
    edges = []
    for ents in df_press["entities_fixed"]:
        valid_ents = [e for e in ents if e not in REMOVE_NODES]
        if len(valid_ents) > 1:
            for pair in combinations(valid_ents, 2):
                edges.append(tuple(sorted(pair)))

    edge_counts = Counter(edges)

    # 만약 데이터가 너무 적으면(10개 미만), 필터링 취소하고 다 넣기
    if len(edge_counts) < 10:
        print("   ⚠️ (알림) '대통령' 제외하니 데이터가 너무 적어 다시 포함합니다.")
        edges = []
        for ents in df_press["entities_fixed"]:
            if len(ents) > 1:
                for pair in combinations(ents, 2):
                    edges.append(tuple(sorted(pair)))
        edge_counts = Counter(edges)

    # 상위 N개 추출
    return edge_counts.most_common(top_n)


# 5. 시각화
broadcasters = df["press"].unique()
fig, axes = plt.subplots(1, len(broadcasters), figsize=(7 * len(broadcasters), 7))
if len(broadcasters) == 1:
    axes = [axes]

for i, press in enumerate(broadcasters):
    print(f"📊 [{press}] 네트워크 그리는 중...")
    press_df = df[df["press"] == press]

    # 그래프 데이터 추출
    top_edges = build_flexible_graph(press_df, top_n=40)  # 상위 40개만

    if not top_edges:
        print(f"   ❌ {press}: 데이터가 정말로 없습니다.")
        axes[i].text(0.5, 0.5, "데이터 없음", ha="center")
        continue

    # 네트워크 생성
    G = nx.Graph()
    for (u, v), w in top_edges:
        G.add_edge(u, v, weight=w)

    # 커뮤니티 탐지 (색상)
    try:
        communities = community.greedy_modularity_communities(G)
        node_color_map = {}
        colors = ["#FF9999", "#66B2FF", "#99FF99", "#FFCC99", "#FFD700"]
        for idx, comm in enumerate(communities):
            c = colors[idx % len(colors)]
            for node in comm:
                node_color_map[node] = c
        node_colors = [node_color_map.get(n, "#CCCCCC") for n in G.nodes()]
    except:
        node_colors = "#66B2FF"

    # 중심성 (크기)
    try:
        pr = nx.pagerank(G)
        node_sizes = [v * 5000 + 300 for v in pr.values()]  # 기본 크기 보장
    except:
        node_sizes = 500

    # 레이아웃
    pos = nx.spring_layout(G, k=0.6, iterations=50)  # k가 클수록 노드 간격 넓어짐

    ax = axes[i]
    nx.draw_networkx_edges(
        G,
        pos,
        alpha=0.4,
        width=[w * 0.1 for u, v, w in G.edges(data="weight")],
        edge_color="gray",
        ax=ax,
    )
    nx.draw_networkx_nodes(
        G, pos, node_size=node_sizes, node_color=node_colors, alpha=0.9, ax=ax
    )
    nx.draw_networkx_labels(
        G,
        pos,
        font_family=plt.rcParams["font.family"],
        font_size=11,
        font_weight="bold",
        ax=ax,
    )

    ax.set_title(f"[{press}] 뉴스 키워드 구조", fontsize=14)
    ax.axis("off")

plt.tight_layout()
os.makedirs("results/figures", exist_ok=True)
save_path = "results/figures/final_network_visualization.png"
plt.savefig(save_path, dpi=300)
print(f"\n✅ 저장 완료: {save_path}")
plt.show()
