from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Tính BMI và dự đoán Cholesterol", page_icon="🩺", layout="wide")

DATA_PATH = Path(__file__).with_name("health.csv")
COL_AGE, COL_BMI, COL_CHOL = "age", "bmi", "chol"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Be Vietnam Pro', sans-serif; }
.stApp { background: #F3F6FB; }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 1.5rem; }
.hero { background: linear-gradient(120deg,#081A32,#16477D); padding:30px 34px; border-radius:18px; color:white; margin-bottom:22px; }
.author-top { color:#B9DDFB; font-size:13px; font-weight:600; margin-bottom:10px; }
.hero h1 { color:white; font-size:clamp(22px,3vw,32px); font-weight:800; line-height:1.3; margin:0 0 8px 0; }
.hero p { color:#D8E7F7; font-size:14px; line-height:1.65; margin:0; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:white; border:1px solid #DFE7F1; border-radius:16px; padding:20px 20px 16px 20px; box-shadow:0 4px 15px rgba(11,31,58,.05); }
.card-heading { color:#12345A; font-size:21px; font-weight:800; margin-bottom:5px; }
.card-description { color:#64748B; font-size:13px; line-height:1.55; min-height:40px; margin-bottom:12px; }
.result-box { background:#EFF6FF; border:1px solid #D5E5FA; border-radius:11px; padding:14px 12px; color:#12345A; line-height:1.8; margin-top:12px; min-height:76px; }
.result-main { font-size:16px; font-weight:700; text-align:center; }
.footer { text-align:center; color:#64748B; font-size:12px; padding:24px 8px 8px; }
div.stButton > button { background:#1456A0; color:white; border:0; border-radius:9px; min-height:43px; font-weight:700; width:100%; }
div.stButton > button:hover { background:#0D407D; color:white; border:0; }
@media (max-width:700px) { .block-container { padding:1rem; } .hero { padding:23px 20px; } }
</style>
""", unsafe_allow_html=True)


def tinh_bmi(cao_cm: float, nang_kg: float) -> float:
    return nang_kg / (cao_cm / 100.0) ** 2


def phan_loai_bmi(bmi: float):
    if bmi < 18.5:
        return "Thiếu cân", "Cần chú ý dinh dưỡng"
    if bmi < 25:
        return "Bình thường", "Nguy cơ thấp"
    if bmi < 30:
        return "Thừa cân", "Cần quan tâm sức khỏe"
    return "Béo phì", "Nên tham khảo chuyên gia y tế"


@st.cache_data(show_spinner=False)
def doc_du_lieu(path_text: str, modified_time: float) -> pd.DataFrame:
    df = pd.read_csv(path_text)
    required = {COL_AGE, COL_BMI, COL_CHOL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"health.csv thiếu các cột bắt buộc: {', '.join(sorted(missing))}")
    data = df[[COL_AGE, COL_BMI, COL_CHOL]].copy()
    for col in [COL_AGE, COL_BMI, COL_CHOL]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < 2:
        raise ValueError("Cần ít nhất 2 dòng dữ liệu hợp lệ để huấn luyện mô hình.")
    if (data[[COL_AGE, COL_BMI]] <= 0).any().any():
        raise ValueError("Tuổi và BMI trong dữ liệu phải lớn hơn 0.")
    return data


# PHẦN ĐẦU
st.markdown("""
<div class="hero">
  <div class="author-top">TÁC GIẢ: Lê Thị Kim Ngân</div>
  <h1>TÍNH TOÁN CHỈ SỐ BMI VÀ DỰ ĐOÁN CHOLESTEROL</h1>
  <p>Ứng dụng giúp tính chỉ số BMI và dự đoán mức Cholesterol dựa trên mô hình hồi quy tuyến tính.</p>
</div>
""", unsafe_allow_html=True)

# DỮ LIỆU VÀ MÔ HÌNH
if not DATA_PATH.exists():
    st.error("Không tìm thấy health.csv. Hãy đặt health.csv cùng thư mục với app.py và đưa tệp này lên GitHub cùng mã nguồn.")
    st.stop()

try:
    health = doc_du_lieu(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    X = health[[COL_AGE, COL_BMI]]
    y = health[COL_CHOL]
    model = LinearRegression().fit(X, y)
except Exception as exc:
    st.error(f"Không thể đọc dữ liệu hoặc huấn luyện mô hình: {exc}")
    st.stop()

# HAI KHỐI SONG SONG TRÁI - PHẢI
left_col, right_col = st.columns(2, gap="large")

with left_col:
    with st.container(border=True):
        st.markdown('<div class="card-heading">1. Tính chỉ số BMI</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-description">Nhập chiều cao và cân nặng để tính BMI và xem nhóm thể trạng.</div>', unsafe_allow_html=True)
        bmi_height = st.number_input("Chiều cao (cm)", min_value=50.0, max_value=250.0, value=170.0, step=0.5, key="bmi_height")
        bmi_weight = st.number_input("Cân nặng (kg)", min_value=2.0, max_value=350.0, value=65.0, step=0.5, key="bmi_weight")
        calc_bmi = st.button("Tính BMI", key="calc_bmi", use_container_width=True)
        if calc_bmi:
            bmi_value = tinh_bmi(bmi_height, bmi_weight)
            group, risk = phan_loai_bmi(bmi_value)
            result_html = f'<div class="result-box"><div class="result-main">BMI = {bmi_value:.1f} kg/m²</div><div style="text-align:center">Nhóm: <b>{group}</b> &nbsp;|&nbsp; Nguy cơ sức khỏe: <b>{risk}</b></div></div>'
        else:
            result_html = '<div class="result-box"><div class="result-main">BMI = -- kg/m²</div><div style="text-align:center">Nhóm: -- &nbsp;|&nbsp; Nguy cơ sức khỏe: --</div></div>'
        st.markdown(result_html, unsafe_allow_html=True)

with right_col:
    with st.container(border=True):
        st.markdown('<div class="card-heading">2. Dự đoán Cholesterol</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-description">Nhập tuổi, chiều cao và cân nặng để dự đoán Cholesterol bằng mô hình hồi quy tuyến tính.</div>', unsafe_allow_html=True)
        age_input = st.number_input("Tuổi", min_value=1, max_value=120, value=35, step=1, key="pred_age")
        pred_height = st.number_input("Chiều cao (cm)", min_value=50.0, max_value=250.0, value=170.0, step=0.5, key="pred_height")
        pred_weight = st.number_input("Cân nặng (kg)", min_value=2.0, max_value=350.0, value=65.0, step=0.5, key="pred_weight")
        predict_button = st.button("Dự đoán", key="predict_chol", use_container_width=True)
        if predict_button:
            bmi_value = tinh_bmi(pred_height, pred_weight)
            bmi_group, _ = phan_loai_bmi(bmi_value)
            x_new = pd.DataFrame([[age_input, bmi_value]], columns=[COL_AGE, COL_BMI])
            cholesterol = float(model.predict(x_new)[0])
            outside = not (health[COL_AGE].min() <= age_input <= health[COL_AGE].max() and health[COL_BMI].min() <= bmi_value <= health[COL_BMI].max())
            result_html = f'<div class="result-box"><div class="result-main">BMI tính được: {bmi_value:.1f} ({bmi_group})</div><div class="result-main">Cholesterol dự đoán: {cholesterol:.2f}</div></div>'
            st.markdown(result_html, unsafe_allow_html=True)
            if outside:
                st.warning("Đầu vào nằm ngoài phạm vi tuổi hoặc BMI của dữ liệu huấn luyện. Kết quả dự đoán có thể kém tin cậy.")
        else:
            st.markdown('<div class="result-box"><div class="result-main">BMI tính được: --</div><div class="result-main">Cholesterol dự đoán: --</div></div>', unsafe_allow_html=True)

# CUỐI TRANG
st.markdown('<div class="footer">TÁC GIẢ | Lê Thị Kim Ngân</div>', unsafe_allow_html=True)
