import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import platform
import os


def set_font():
    if platform.system() == "Darwin":
        plt.rc("font", family="AppleGothic")
    elif platform.system() == "Windows":
        plt.rc("font", family="Malgun Gothic")
    else:
        plt.rc("font", family="NanumBarunGothic")
    plt.rc("axes", unicode_minus=False)


set_font()

# 1. 데이터 로드
try:
    df = pd.read_csv("results/data/analysis_full_result.csv")
    df["title"] = df["title"].fillna("")
except FileNotFoundError:
    print("데이터 파일이 없습니다. 더미 데이터로 실행합니다.")
    df = pd.DataFrame(
        {
            "press": ["mbc"] * 30,
            "title": [
                "국민의힘 '이재명 독주' 강력 비판",  # 인용형
                "야당, 예산안 단독 처리에 반발",  # 인용형
                "개혁 입법 지지부진, 답답한 시민들",  # 재촉형
                "검찰 개혁 속도 더디다, 지지층 우려",  # 재촉형
                "이재명 정부 경제 정책 실정 논란",  # 직접 비판 (이건 적어야 함)
            ]
            * 6,
            "sentiment": ["negative"] * 30,
        }
    )

# 2. 분류 키워드 정의
keywords = {
    "Quote (야당 반발 인용)": [
        "국민의힘",
        "야당",
        "與",
        "반발",
        "비판",
        "비난",
        "공세",
        "주장",
        "국힘",
        "나경원",
        "장동혁",
        "송언석",
    ],
    "Urging (개혁 재촉/우려)": [
        "더디다",
        "지지부진",
        "답답",
        "속도",
        "촉구",
        "우려",
        "아쉽",
        "실망",
        "즉각",
        "필요",
        "엄중",
        "경고",
    ],
    "Direct (직접 비판)": [
        "독단",
        "무능",
        "실정",
        "비리",
        "의혹",
        "참사",
        "포퓰리즘",
        "논란",
        "조작",
        "불법",
        "사건",
        "수사",
        "영장",
        "내란",
        "계엄",
        "대장동",
        "인사청탁",
        "모욕",
        "명예훼손",
    ],
}

# 3. 분석 로직
target_pres = ["이재명", "대통령", "현 정부", "민주당"]
results = []

# mbc만 필터링 (mbc의 역설을 증명해야 하므로)
mbc_neg = df[(df["press"] == "mbc") & (df["sentiment"] == "negative")]

count_type = {"Quote": 0, "Urging": 0, "Direct": 0, "Unclassified": 0}

for title in mbc_neg["title"]:
    # 현 정부 관련 기사인가?
    if any(t in title for t in target_pres):
        found_type = False

        # 1. 인용형 체크
        if any(k in title for k in keywords["Quote (야당 반발 인용)"]):
            count_type["Quote"] += 1
            found_type = True
        # 2. 재촉형 체크
        elif any(k in title for k in keywords["Urging (개혁 재촉/우려)"]):
            count_type["Urging"] += 1
            found_type = True
        # 3. 직접 비판 체크
        elif any(k in title for k in keywords["Direct (직접 비판)"]):
            count_type["Direct"] += 1
            found_type = True

        if not found_type:
            count_type["Unclassified"] += 1

# 결과 데이터프레임
type_df = pd.DataFrame(list(count_type.items()), columns=["Context_Type", "Count"])
type_df["Ratio"] = (type_df["Count"] / type_df["Count"].sum()) * 100

# 4. 시각화
plt.figure(figsize=(8, 6))
colors = [
    "#95a5a6",
    "#f1c40f",
    "#e74c3c",
    "#bdc3c7",
]  # 회색(인용), 노랑(재촉), 빨강(비판)
sns.barplot(
    data=type_df, x="Context_Type", y="Ratio", palette=colors, hue="Context_Type", legend=False
)
plt.title('MBC의 "현 정부(이재명)" 관련 부정 기사 유형 분석')
plt.ylabel("비율 (%)")
plt.ylim(0, 100)

for index, row in type_df.iterrows():
    plt.text(index, row.Ratio + 2, f"{row.Ratio:.1f}%", ha="center", fontweight="bold")

output_dir = "results/figures"
os.makedirs(output_dir, exist_ok=True)
plt.savefig(os.path.join(output_dir, "mbc_negative_context.png"))
print("Saved: mbc_negative_context.png")
print(type_df)
