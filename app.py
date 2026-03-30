import pandas as pd
import streamlit as st

# ================================
# 기본 설정
# ================================
st.set_page_config(
    page_title="인천공항 대기시간 예측 서비스",
    page_icon="🛫",
    layout="wide"
)

# ================================
# 데이터 불러오기
# ================================
DATA_PATH = "streamlit_service_data.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    # Outside 제거
    df = df[df["area"] != "Outside"]

    return df

df = load_data()

# ================================
# 시간 변환 함수
# ================================
def minute_to_time(x):
    x = int(x) - 1
    h = x // 60
    m = x % 60
    return f"{h:02d}:{m:02d}"

# ================================
# 표시 포맷 함수
# ================================
def format_time(x):
    if x < 1:
        return "1분 미만"
    return f"{int(round(x))}분"

def format_error(x):
    if x > 0:
        return f"+{round(x,1)}"
    return f"{round(x,1)}"

# ================================
# 제목
# ================================
st.title("🛫 인천공항 대기시간 예측 서비스")
st.markdown("대기행렬이론 + XGBoost 기반 예측")

# ================================
# 사이드바
# ================================
st.sidebar.header("설정")

time_index = st.sidebar.slider("시간 선택 (분)", 1, 1440, 600)
selected_area = st.sidebar.selectbox(
    "구역 선택",
    ["전체"] + sorted(df["area"].unique().tolist())
)

# ================================
# 시간 표시
# ================================
time_str = minute_to_time(time_index)
st.subheader(f"📍 선택 시간: {time_str}")

# ================================
# 데이터 필터링
# ================================
filtered = df[df["time_index"] == time_index]

if selected_area != "전체":
    filtered = filtered[filtered["area"] == selected_area]

# ================================
# 표 만들기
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

# ================================
# 출력
# ================================
st.markdown("### 📊 구역별 대기시간")

st.dataframe(result, use_container_width=True)

# ================================
# 오차 요약
# ================================
st.markdown("### 📉 오차 분석")

col1, col2, col3 = st.columns(3)

col1.metric("평균 오차", f"{filtered['error'].mean():.2f}")
col2.metric("평균 절대오차", f"{filtered['abs_error'].mean():.2f}")
col3.metric("최대 절대오차", f"{filtered['abs_error'].max():.2f}")

# ================================
# 그래프 (선택)
# ================================
st.markdown("### 📈 시간별 변화")

chart_area = st.selectbox("그래프 구역 선택", sorted(df["area"].unique()))

chart_df = df[df["area"] == chart_area].copy()
chart_df = chart_df.sort_values("time_index")

chart_df["time"] = chart_df["time_index"].apply(minute_to_time)

chart_df = chart_df.set_index("time")

st.line_chart(chart_df[["waiting_time", "pred"]])

# ================================
# 하단 메시지
# ================================
st.markdown("---")
st.success("대기행렬이론 + 머신러닝 기반 공항 대기시간 예측 서비스")
