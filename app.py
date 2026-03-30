import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="인천공항 대기시간 예측 서비스",
    page_icon="🛫",
    layout="wide"
)

DATA_PATH = "streamlit_service_data.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df[df["area"] != "Outside"].copy()
    df = df.sort_values(["time_index", "area"]).reset_index(drop=True)
    return df

df = load_data()

def minute_to_time(x):
    x = int(x) - 1
    h = x // 60
    m = x % 60
    return f"{h:02d}:{m:02d}"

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
    return f"{sign}{round(x, 2)}분"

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

st.title("🛫 인천공항 대기시간 예측 서비스")
st.markdown("대기행렬이론 기반 실제 대기시간 계산 + XGBoost 기반 예측")

st.sidebar.header("🔎 조회 설정")

date_options = ["09.01", "09.02", "09.03", "09.04", "09.05"]
selected_date = st.sidebar.selectbox("날짜 선택", date_options)

selected_day = date_options.index(selected_date)

day_start = selected_day * 1440 + 1
day_end = (selected_day + 1) * 1440

time_index = st.sidebar.slider(
    "시간 선택",
    min_value=day_start,
    max_value=day_end,
    value=day_start
)

areas = sorted(df["area"].unique().tolist())
selected_area = st.sidebar.selectbox("구역 선택", ["전체"] + areas)

display_time = ((time_index - 1) % 1440) + 1
time_str = minute_to_time(display_time)

st.subheader(f"📍 {selected_date} {time_str}")

filtered = df[df["time_index"] == time_index].copy()

all_areas = sorted(df["area"].unique())
filtered = filtered.set_index("area").reindex(all_areas).reset_index()

if selected_area != "전체":
    filtered = filtered[filtered["area"] == selected_area].copy()

col1, col2, col3, col4 = st.columns(4)

col1.metric("평균 실제", format_time(filtered["waiting_time"].mean()))
col2.metric("평균 예측", format_time(filtered["pred"].mean()))
col3.metric("평균 절대오차", format_time(filtered["abs_error"].mean()))

if not filtered.empty:
    top_area = filtered.sort_values("pred", ascending=False).iloc[0]
    col4.metric("최대 혼잡 구역", top_area["area"])
else:
    col4.metric("최대 혼잡 구역", "-")

result = filtered.copy()
result["실제 대기시간"] = result["waiting_time"].apply(format_time)
result["예측 대기시간"] = result["pred"].apply(format_time)
result["오차"] = result["error"].apply(format_error)
result["절대오차"] = result["abs_error"].apply(format_time)
result["혼잡도"] = result["pred"].apply(get_level)

result = result.rename(columns={"area": "구역"})
result = result[["구역", "실제 대기시간", "예측 대기시간", "오차", "절대오차", "혼잡도"]]

st.markdown("### 📊 구역별 대기시간")
st.dataframe(result, use_container_width=True, hide_index=True)

st.markdown("### 📉 오차 분석")
c1, c2, c3 = st.columns(3)
c1.metric("평균 오차", f"{filtered['error'].mean():.2f}분")
c2.metric("평균 절대오차", f"{filtered['abs_error'].mean():.2f}분")
c3.metric("최대 절대오차", f"{filtered['abs_error'].max():.2f}분")

st.markdown("### 📈 시간별 변화")

chart_area = st.selectbox("그래프 구역 선택", areas)

chart_df = df[
    (df["area"] == chart_area) &
    (df["time_index"] >= day_start) &
    (df["time_index"] <= day_end)
].copy()

chart_df["minute_in_day"] = ((chart_df["time_index"] - 1) % 1440) + 1
chart_df["time_label"] = chart_df["minute_in_day"].apply(minute_to_time)
chart_df = chart_df.sort_values("minute_in_day")
chart_df = chart_df.set_index("time_label")

st.line_chart(chart_df[["waiting_time", "pred"]], use_container_width=True)

st.markdown("---")
st.success("대기행렬이론 + 머신러닝 기반 공항 대기시간 예측 서비스 완성")
