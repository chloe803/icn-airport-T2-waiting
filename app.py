import pandas as pd
import numpy as np
import streamlit as st

# ================================
# 기본 설정
# ================================
st.set_page_config(
    page_title="인천공항 대기시간 예측 서비스",
    page_icon="🛫",
    layout="wide"
)

DATA_PATH = "streamlit_service_data.csv"

# ================================
# 데이터 로드
# ================================
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    # Outside 제거
    df = df[df["area"] != "Outside"]

    # 날짜 생성 (1440 = 하루)
    df["date_idx"] = (df.index // 1440).astype(int)

    date_map = {
        0: "09.01",
        1: "09.02",
        2: "09.03",
        3: "09.04",
        4: "09.05"
    }

    df["date"] = df["date_idx"].map(date_map)

    return df

df = load_data()

# ================================
# 시간 변환
# ================================
def minute_to_time(x):
    x = int(x) - 1
    h = x // 60
    m = x % 60
    return f"{h:02d}:{m:02d}"

# ================================
# 표시 포맷
# ================================
def format_time(x):
    if pd.isna(x):
        return "-"
    if x < 1:
        return "1분 미만"
    return f"{int(round(x))}분"

def format_error(x):
    if pd.isna(x):
        return "-"
    sign = "+" if x > 0 else ""
    return f"{sign}{round(x,1)}"

# ================================
# 제목
# ================================
st.title("🛫 인천공항 대기시간 예측 서비스")
st.markdown("대기행렬이론 + XGBoost 기반 시계열 예측")

# ================================
# 사이드바
# ================================
st.sidebar.header("🔎 조회 설정")

date_list = ["09.01", "09.02", "09.03", "09.04", "09.05"]

selected_date = st.sidebar.selectbox("날짜 선택", date_list)

time_index = st.sidebar.slider("시간 선택", 1, 1440, 600)

areas = sorted(df["area"].unique())
selected_area = st.sidebar.selectbox("구역 선택", ["전체"] + areas)

# ================================
# 시간 표시
# ================================
time_str = minute_to_time(time_index)
st.subheader(f"📍 {selected_date} {time_str}")

# ================================
# 데이터 필터링
# ================================
filtered = df[
    (df["time_index"] == time_index) &
    (df["date"] == selected_date)
]

# 👉 모든 구역 강제 포함
all_areas = sorted(df["area"].unique())
filtered = filtered.set_index("area").reindex(all_areas).reset_index()

# ================================
# 요약 카드
# ================================
col1, col2, col3, col4 = st.columns(4)

col1.metric("평균 실제", format_time(filtered["waiting_time"].mean()))
col2.metric("평균 예측", format_time(filtered["pred"].mean()))
col3.metric("평균 절대오차", format_time(filtered["abs_error"].mean()))

top_area = filtered.sort_values("pred", ascending=False).head(1)
if len(top_area) > 0:
    col4.metric("최대 혼잡 구역", top_area.iloc[0]["area"])

# ================================
# 표 출력
# ================================
result = filtered.copy()

result["실제 대기시간"] = result["waiting_time"].apply(format_time)
result["예측 대기시간"] = result["pred"].apply(format_time)
result["오차"] = result["error"].apply(format_error)
result["절대오차"] = result["abs_error"].apply(format_time)

result = result[[
    "area",
    "실제 대기시간",
    "예측 대기시간",
    "오차",
    "절대오차"
]]

result = result.rename(columns={"area": "구역"})

st.markdown("### 📊 구역별 대기시간")
st.dataframe(result, use_container_width=True)

# ================================
# 오차 분석
# ================================
st.markdown("### 📉 오차 분석")

c1, c2, c3 = st.columns(3)
c1.metric("평균 오차", f"{filtered['error'].mean():.2f}")
c2.metric("평균 절대오차", f"{filtered['abs_error'].mean():.2f}")
c3.metric("최대 절대오차", f"{filtered['abs_error'].max():.2f}")

# ================================
# 혼잡도 표시
# ================================
def get_level(x):
    if pd.isna(x):
        return "-"
    if x < 10:
        return "원활"
    elif x < 20:
        return "보통"
    elif x < 30:
        return "혼잡"
    else:
        return "매우 혼잡"

result_level = filtered.copy()
result_level["혼잡도"] = result_level["pred"].apply(get_level)

st.markdown("### 🔥 혼잡도 분포")
st.dataframe(result_level[["area", "pred", "혼잡도"]].rename(columns={
    "area": "구역",
    "pred": "예측"
}))

# ================================
# 그래프
# ================================
st.markdown("### 📈 시간별 변화")

chart_area = st.selectbox("그래프 구역 선택", areas)

chart_df = df[
    (df["area"] == chart_area) &
    (df["date"] == selected_date)
].copy()

chart_df = chart_df.sort_values("time_index")

chart_df["time"] = chart_df["time_index"].apply(minute_to_time)
chart_df = chart_df.set_index("time")

st.line_chart(chart_df[["waiting_time", "pred"]])

# ================================
# 하단
# ================================
st.markdown("---")
st.success("대기행렬이론 + 머신러닝 기반 공항 대기시간 예측 서비스 완성")
