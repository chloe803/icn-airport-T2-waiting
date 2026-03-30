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
DEFAULT_DATES = ["09.01", "09.02", "09.03", "09.04", "09.05"]
REMOVE_OUTSIDE = True
KEEP_GREATHALL = True  # 현재 포함 유지


# ================================
# 유틸 함수
# ================================
def format_wait_time(x):
    """대기시간 표시 형식 변환"""
    if pd.isna(x):
        return "-"
    x = float(x)
    if x < 1:
        return "1분 미만"
    return f"{int(round(x))}분"


def format_error(x):
    """오차 표시 형식"""
    if pd.isna(x):
        return "-"
    x = float(x)
    sign = "+" if x > 0 else ""
    if abs(x) < 1:
        return f"{sign}{x:.2f}분"
    return f"{sign}{x:.1f}분"


def minute_to_hhmm(minute_idx):
    """
    1~1440 -> HH:MM 변환
    1 -> 00:00
    60 -> 00:59
    61 -> 01:00
    1440 -> 23:59
    """
    minute_idx = int(minute_idx)
    total_minutes = minute_idx - 1
    hh = total_minutes // 60
    mm = total_minutes % 60
    return f"{hh:02d}:{mm:02d}"


def build_time_options():
    return {minute_to_hhmm(i): i for i in range(1, 1441)}


def normalize_date_label(x):
    """날짜 라벨을 09.01 형태로 정리"""
    if pd.isna(x):
        return None
    s = str(x).strip()

    # YYYY-MM-DD 또는 YYYY/MM/DD
    try:
        dt = pd.to_datetime(s, errors="raise")
        return dt.strftime("%m.%d")
    except Exception:
        pass

    # 0901 / 09-01 / 09.01 / 9/1 같은 값 처리
    s = s.replace("/", ".").replace("-", ".")
    parts = s.split(".")
    parts = [p for p in parts if p != ""]

    if len(parts) >= 2:
        try:
            mm = int(parts[-2])
            dd = int(parts[-1])
            return f"{mm:02d}.{dd:02d}"
        except Exception:
            return s

    return s


def infer_date_and_minute(df):
    """
    날짜 정보가 없더라도 최대한 자동 추론
    우선순위:
    1) date/day 컬럼 존재 시 사용
    2) time_index가 1440 초과이면 1440 단위로 날짜 분리
    3) 같은 (area, time_index) 중복 등장 횟수로 날짜 추론
    4) 전부 안 되면 09.01 단일 날짜로 처리
    """
    df = df.copy()

    # 원본 순서 보존용
    df["_row_order"] = np.arange(len(df))

    # 필수 컬럼 체크
    required = ["time_index", "area", "waiting_time", "pred", "error", "abs_error"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"필수 컬럼이 없습니다: {missing}")

    # time_index 숫자형 변환
    df["time_index"] = pd.to_numeric(df["time_index"], errors="coerce")
    df = df.dropna(subset=["time_index"]).copy()
    df["time_index"] = df["time_index"].astype(int)

    # 1) date/day 컬럼이 있는 경우
    for c in ["date", "day", "datetime", "dt"]:
        if c in df.columns:
            if c == "datetime":
                parsed = pd.to_datetime(df[c], errors="coerce")
                if parsed.notna().sum() > 0:
                    df["date_label"] = parsed.dt.strftime("%m.%d")
                    if "time_index" not in df.columns or df["time_index"].max() > 1440:
                        df["minute_in_day"] = parsed.dt.hour * 60 + parsed.dt.minute + 1
                    else:
                        df["minute_in_day"] = df["time_index"]
                    return df

            else:
                temp = df[c].apply(normalize_date_label)
                if temp.notna().sum() > 0:
                    df["date_label"] = temp
                    if df["time_index"].max() > 1440:
                        df["minute_in_day"] = ((df["time_index"] - 1) % 1440) + 1
                    else:
                        df["minute_in_day"] = df["time_index"]
                    return df

    # 2) time_index가 전체 기간 기준으로 이어진 경우
    max_t = df["time_index"].max()
    if max_t > 1440:
        df["day_idx"] = ((df["time_index"] - 1) // 1440).astype(int)
        df["minute_in_day"] = ((df["time_index"] - 1) % 1440) + 1

        unique_day_idx = sorted(df["day_idx"].unique())
        if len(unique_day_idx) <= len(DEFAULT_DATES):
            mapping = {d: DEFAULT_DATES[i] for i, d in enumerate(unique_day_idx)}
        else:
            mapping = {d: f"DAY{d+1}" for d in unique_day_idx}

        df["date_label"] = df["day_idx"].map(mapping)
        return df

    # 3) time_index가 1~1440 반복되고 날짜 컬럼이 없는 경우
    #    같은 (area, time_index)가 여러 번 등장하면 파일 순서 기반으로 날짜 추론
    dup_max = df.groupby(["area", "time_index"]).size().max()
    if pd.notna(dup_max) and dup_max > 1:
        df = df.sort_values(["area", "time_index", "_row_order"]).copy()
        df["day_idx"] = df.groupby(["area", "time_index"]).cumcount()

        unique_day_idx = sorted(df["day_idx"].unique())
        if len(unique_day_idx) <= len(DEFAULT_DATES):
            mapping = {d: DEFAULT_DATES[i] for i, d in enumerate(unique_day_idx)}
        else:
            mapping = {d: f"DAY{d+1}" for d in unique_day_idx}

        df["date_label"] = df["day_idx"].map(mapping)
        df["minute_in_day"] = df["time_index"]
        return df

    # 4) 마지막 fallback
    df["date_label"] = DEFAULT_DATES[0]
    df["minute_in_day"] = df["time_index"]
    return df


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    df = infer_date_and_minute(df)

    # 숫자형 변환
    for col in ["waiting_time", "pred", "error", "abs_error"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Outside 제거
    if REMOVE_OUTSIDE:
        df = df[df["area"].astype(str).str.lower() != "outside"].copy()

    # GreatHall 포함 여부
    if not KEEP_GREATHALL:
        df = df[df["area"].astype(str).str.lower() != "greathall"].copy()

    # 정렬
    df = df.sort_values(["date_label", "minute_in_day", "area"]).reset_index(drop=True)

    return df


def add_summary_cards(sub_df):
    actual_mean = sub_df["waiting_time"].mean()
    pred_mean = sub_df["pred"].mean()
    mae_mean = sub_df["abs_error"].mean()
    max_area_row = sub_df.sort_values("pred", ascending=False).head(1)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("평균 실제 대기시간", format_wait_time(actual_mean))
    with c2:
        st.metric("평균 예측 대기시간", format_wait_time(pred_mean))
    with c3:
        st.metric("평균 절대오차", format_wait_time(mae_mean))
    with c4:
        if len(max_area_row) > 0:
            top_area = max_area_row.iloc[0]["area"]
            top_pred = max_area_row.iloc[0]["pred"]
            st.metric("예측 혼잡 최고 구역", f"{top_area} ({format_wait_time(top_pred)})")
        else:
            st.metric("예측 혼잡 최고 구역", "-")


def prepare_display_table(sub_df):
    show_df = sub_df.copy()

    show_df["실제 대기시간"] = show_df["waiting_time"].apply(format_wait_time)
    show_df["예측 대기시간"] = show_df["pred"].apply(format_wait_time)
    show_df["오차(pred-actual)"] = show_df["error"].apply(format_error)
    show_df["절대오차"] = show_df["abs_error"].apply(format_wait_time)

    # 모델 설명용 정렬: 예측 대기시간 큰 순
    show_df = show_df.sort_values(["pred", "abs_error"], ascending=[False, False])

    display_cols = ["area", "실제 대기시간", "예측 대기시간", "오차(pred-actual)", "절대오차"]
    show_df = show_df[display_cols].rename(columns={"area": "구역"})

    return show_df


def get_congestion_label(pred):
    if pd.isna(pred):
        return "-"
    pred = float(pred)
    if pred < 10:
        return "원활"
    elif pred < 20:
        return "보통"
    elif pred < 30:
        return "혼잡"
    else:
        return "매우 혼잡"


def prepare_chart_df(df_date_area):
    chart_df = df_date_area[["minute_in_day", "waiting_time", "pred"]].copy()
    chart_df["time_label"] = chart_df["minute_in_day"].apply(minute_to_hhmm)
    chart_df = chart_df.set_index("time_label")[["waiting_time", "pred"]]
    chart_df.columns = ["실제", "예측"]
    return chart_df


# ================================
# 데이터 로드
# ================================
try:
    df = load_data()
except FileNotFoundError:
    st.error(f"'{DATA_PATH}' 파일을 찾을 수 없습니다. app.py와 같은 폴더에 파일을 두세요.")
    st.stop()
except Exception as e:
    st.error(f"데이터 로드 중 오류가 발생했습니다: {e}")
    st.stop()

if df.empty:
    st.warning("표시할 데이터가 없습니다.")
    st.stop()


# ================================
# 헤더
# ================================
st.title("🛫 인천공항 대기시간 예측 서비스")
st.caption("대기행렬이론 기반 실제 대기시간 계산 + XGBoost 기반 미래 대기시간 예측")

with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**대기시간 계산**")
        st.write("대기행렬이론 기반")
    with c2:
        st.markdown("**예측 모델**")
        st.write("XGBoost 시계열 예측")
    with c3:
        st.markdown("**성능 지표**")
        st.write("평균 오차 약 5분 수준")
    with c4:
        st.markdown("**한계**")
        st.write("혼잡 급증 구간 오차 증가")


# ================================
# 사이드바 필터
# ================================
st.sidebar.header("🔎 조회 조건")

available_dates = sorted(df["date_label"].dropna().unique().tolist())
date_selected = st.sidebar.selectbox("날짜 선택", available_dates, index=0)

time_map = build_time_options()
time_labels = list(time_map.keys())

# 기본값 09:00 근처
default_time_idx = 540  # 09:00 -> minute index 541, but selectbox index is 540 because 0-based
time_selected_label = st.sidebar.selectbox("시간 선택", time_labels, index=min(default_time_idx, len(time_labels)-1))
time_selected = time_map[time_selected_label]

available_areas = sorted(df["area"].dropna().unique().tolist())
area_options = ["전체"] + available_areas
area_selected = st.sidebar.selectbox("구역 선택 (선택)", area_options, index=0)

show_chart = st.sidebar.checkbox("시간별 변화 그래프 보기", value=True)
show_top_area = st.sidebar.checkbox("상위 혼잡 구역 강조", value=True)


# ================================
# 선택 데이터
# ================================
df_date = df[df["date_label"] == date_selected].copy()
df_time = df_date[df_date["minute_in_day"] == time_selected].copy()

if area_selected != "전체":
    df_time = df_time[df_time["area"] == area_selected].copy()

# ================================
# 상단 상태 표시
# ================================
st.subheader(f"📍 {date_selected} {time_selected_label} 기준 구역별 대기시간")

if df_time.empty:
    st.warning("선택한 조건에 해당하는 데이터가 없습니다.")
    st.stop()

add_summary_cards(df_time)

# 혼잡 상위 구역 강조
if show_top_area and area_selected == "전체":
    top3 = df_time.sort_values("pred", ascending=False).head(3).copy()
    if len(top3) > 0:
        st.markdown("### 🔥 예측 기준 상위 혼잡 구역")
        cols = st.columns(min(3, len(top3)))
        for i, (_, row) in enumerate(top3.iterrows()):
            with cols[i]:
                with st.container(border=True):
                    st.markdown(f"**{row['area']}**")
                    st.write(f"예측 대기시간: {format_wait_time(row['pred'])}")
                    st.write(f"실제 대기시간: {format_wait_time(row['waiting_time'])}")
                    st.write(f"혼잡도: {get_congestion_label(row['pred'])}")


# ================================
# 메인 표
# ================================
st.markdown("### 📋 구역별 상세 결과")

display_df = prepare_display_table(df_time)
st.dataframe(display_df, use_container_width=True, hide_index=True)

# 다운로드
csv_download = df_time.copy()
csv_download = csv_download[["date_label", "minute_in_day", "area", "waiting_time", "pred", "error", "abs_error"]]
csv_download = csv_download.rename(columns={
    "date_label": "date",
    "minute_in_day": "time_index"
})

st.download_button(
    label="⬇️ 현재 조회 결과 CSV 다운로드",
    data=csv_download.to_csv(index=False, encoding="utf-8-sig"),
    file_name=f"airport_waiting_{date_selected}_{time_selected_label.replace(':', '')}.csv",
    mime="text/csv"
)


# ================================
# 오차 분석
# ================================
st.markdown("### 📊 오차 분석")

err1, err2, err3, err4 = st.columns(4)
with err1:
    st.metric("평균 오차", format_error(df_time["error"].mean()))
with err2:
    st.metric("평균 절대오차", format_wait_time(df_time["abs_error"].mean()))
with err3:
    st.metric("최대 절대오차", format_wait_time(df_time["abs_error"].max()))
with err4:
    worst_row = df_time.sort_values("abs_error", ascending=False).head(1)
    if len(worst_row) > 0:
        st.metric("오차 최대 구역", worst_row.iloc[0]["area"])
    else:
        st.metric("오차 최대 구역", "-")

with st.expander("모델 해석 포인트 보기"):
    st.markdown(
        """
- **error = pred - actual**
- **양수 오차**: 예측이 실제보다 크게 나온 경우
- **음수 오차**: 예측이 실제보다 작게 나온 경우
- **abs_error**: 절대오차로, 모델 성능 설명 시 핵심 지표
- 일반적으로 **혼잡 급증 시간대**에서 오차가 커질 수 있음
        """
    )


# ================================
# 그래프
# ================================
if show_chart:
    st.markdown("### 📈 시간별 변화 그래프")

    if area_selected == "전체":
        chart_area = st.selectbox(
            "그래프를 볼 구역 선택",
            available_areas,
            index=0,
            key="chart_area_select"
        )
    else:
        chart_area = area_selected

    df_chart_src = df_date[df_date["area"] == chart_area].copy()

    if not df_chart_src.empty:
        chart_df = prepare_chart_df(df_chart_src)
        st.line_chart(chart_df, use_container_width=True)

        latest_row = df_chart_src[df_chart_src["minute_in_day"] == time_selected]
        if not latest_row.empty:
            r = latest_row.iloc[0]
            with st.container(border=True):
                st.markdown(f"**{chart_area} / {date_selected} {time_selected_label}**")
                st.write(f"실제 대기시간: {format_wait_time(r['waiting_time'])}")
                st.write(f"예측 대기시간: {format_wait_time(r['pred'])}")
                st.write(f"오차: {format_error(r['error'])}")
                st.write(f"절대오차: {format_wait_time(r['abs_error'])}")
    else:
        st.info("해당 구역 그래프 데이터를 찾을 수 없습니다.")


# ================================
# 하단 요약
# ================================
st.markdown("---")
st.markdown("### 🎤 발표용 핵심 요약")

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.markdown("**1. 대기시간 계산**")
        st.write("대기행렬이론(M/M/s) 기반으로 실제 대기시간을 계산했습니다.")
        st.markdown("**2. 예측 모델**")
        st.write("XGBoost 기반 시계열 예측으로 미래 대기시간을 추정했습니다.")

with col2:
    with st.container(border=True):
        st.markdown("**3. 성능**")
        st.write("평균 절대오차 약 5분 수준의 현실적인 예측 성능을 확보했습니다.")
        st.markdown("**4. 한계**")
        st.write("혼잡이 급증하는 구간에서는 예측 오차가 커질 수 있습니다.")

st.success("대기행렬이론 + 머신러닝 기반 공항 대기시간 예측 서비스 완성 단계")
