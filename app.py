import os
import sys

try:
    import tensorflow as tf
    if not hasattr(tf, 'compat'):
        print("CRITICAL: TensorFlow가 정상적으로 로드되었으나 'compat' 모듈이 누락되었습니다.", file=sys.stderr)
except ImportError as e:
    print(f"CRITICAL: 가상환경 내에서 tensorflow 임포트 자체를 실패했습니다. 에러명: {e}", file=sys.stderr)

import base64
import io
import streamlit as st
import numpy as np

os.environ['TF_USE_LEGACY_KERAS'] = '1'

import tf_keras as keras
sys.modules['keras'] = keras
sys.modules['tensorflow.keras'] = keras

from model_utils import load_mobilevit_model
import vlm_client

st.set_page_config(
    page_title="AI vs REAL Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

def load_css(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("./styles/style.css")

# ── 실행 기록: 돌려본 사진과 출력 문구를 demo_samples/runs/ 아래에 남긴다 ──────────
RUNS_DIR = os.path.join("demo_samples", "runs")


def save_run(name, image_bytes, heatmap_png, prob, text=None, run_dir=None):
    """사진·히트맵·결과 문구를 실행 1건당 폴더 하나에 저장한다.
    해설이 나중에 끝나면 같은 폴더의 result.txt를 다시 쓴다."""
    import re
    from datetime import datetime
    if run_dir is None:
        stem = re.sub(r'[\\/:*?"<>|\s]+', "_", os.path.splitext(name)[0])[:40] or "image"
        run_dir = os.path.join(RUNS_DIR, f"{datetime.now():%Y%m%d_%H%M%S}_{stem}")
        os.makedirs(run_dir, exist_ok=True)
        ext = os.path.splitext(name)[1].lower() or ".jpg"
        with open(os.path.join(run_dir, f"input{ext}"), "wb") as f:
            f.write(image_bytes)
        with open(os.path.join(run_dir, "heatmap.png"), "wb") as f:
            f.write(heatmap_png)
    is_ai = prob < 0.5
    lines = [
        f"파일: {name}",
        f"판정: {'AI 생성' if is_ai else '실제 사진'}",
        f"확신도: {(1 - prob if is_ai else prob):.1%}",
        f"실제 사진일 확률(score): {prob:.4f} / 기준 0.50",
        "",
        "[VLM 해설]",
        text if text else "(해설 없음)",
    ]
    with open(os.path.join(run_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return run_dir

mobilevit_model = load_mobilevit_model()

# ── VLM 서버 주소 (Colab 터널 주소는 켤 때마다 바뀌므로 화면에서 바꿀 수 있게 둔다) ──
with st.sidebar:
    st.markdown("**VLM 서버**")
    vlm_url = st.text_input("주소", value=vlm_client.default_url(),
                            help="로컬은 http://127.0.0.1:8502, Colab은 trycloudflare.com 주소")
    vlm_info = vlm_client.health(vlm_url)
    if vlm_info is None:
        st.caption("연결 안 됨")
    else:
        st.caption(f"{vlm_info.get('device')} · 어댑터 {vlm_info.get('adapter')}")

# ── Header ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header">
  <p class="main-title">AI vs REAL Image Detection</p>
  <p class="sub-title">이미지 위변조 탐지 시스템</p>
</div>
""", unsafe_allow_html=True)

# ── Upload Zone (centered) ───────────────────────────────────────────────────────
_, col_up, _ = st.columns([1, 4, 1])
with col_up:
    user_image = st.file_uploader(
        "이미지를 드래그하거나 클릭하여 업로드 (png, jpg, jpeg)",
        ["png", "jpg", "jpeg"],
        label_visibility="visible"
    )

# ── Analysis Flow ────────────────────────────────────────────────────────────────
if user_image is not None:
    image_bytes = user_image.read()
    image_b64 = base64.b64encode(image_bytes).decode()
    file_key = f"{user_image.name}_{len(image_bytes)}"

    # 세션 상태를 활용해 동일 파일 업로드 시 재연산 방지
    if st.session_state.get("file_key") != file_key:
        with st.spinner("Analyzing…"):
            try:
                # 학생 VLM이 학습 때 본 것과 같은 전처리로 판정·히트맵·크롭을 만든다
                vlm_dir, vlm_meta, heatmap_img = vlm_client.prepare(
                    image_bytes, mobilevit_model, f"{abs(hash(file_key)):x}")
                prob_val = vlm_meta["mobilevit_prob_real"]
                img_buffer = io.BytesIO()
                heatmap_img.save(img_buffer, format="PNG")
                heatmap_b64 = base64.b64encode(img_buffer.getvalue()).decode()
                try:
                    run_dir = save_run(user_image.name, image_bytes, img_buffer.getvalue(), prob_val)
                except OSError as e:
                    run_dir = None
                    print(f"[run] 기록 저장 실패: {e}", file=sys.stderr)

                st.session_state.update({
                    "run_dir": run_dir,
                    "run_name": user_image.name,
                    "file_key": file_key,
                    "prob": prob_val,
                    "image_b64": image_b64,
                    "heatmap_b64": heatmap_b64,
                    "vlm_dir": vlm_dir,
                    "vlm_meta": vlm_meta,
                    "vlm_text": None,
                })
            except Exception as e:
                st.session_state.pop("file_key", None)
                st.error(f"Error during analysis: {e}")

    if st.session_state.get("file_key") == file_key:
        prob        = st.session_state["prob"]
        image_b64   = st.session_state["image_b64"]
        heatmap_b64 = st.session_state["heatmap_b64"]

        is_ai       = prob < 0.5
        result_word = "AI Generated" if is_ai else "REAL"
        confidence  = 1 - prob if is_ai else prob
        
        bar_class   = "bar-fill-ai" if is_ai else "bar-fill-real"
        badge_class = "badge-ai"    if is_ai else "badge-real"
        bar_pct     = f"{confidence * 100:.1f}"

        st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)

        # ── Image + Result side-by-side (상단 레이아웃) ──────────────────────────
        col_img, col_res = st.columns([1, 1], gap="large")

        with col_img:
            st.markdown('<p class="section-label">Input Image</p>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="image-preview">'
                f'<img src="data:image/jpeg;base64,{image_b64}"/>'
                f'</div>',
                unsafe_allow_html=True
            )

        with col_res:
            st.markdown('<p class="section-label">Analysis Result</p>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="result-card">
              <span class="verdict-badge {badge_class}">{result_word}</span>
              <p class="confidence-value">{confidence:.1%}</p>
              <p class="confidence-sub">Confidence</p>
              <div class="bar-track">
                <div class="bar-fill {bar_class}" style="width:{bar_pct}%;"></div>
              </div>
              <p class="result-meta">score {prob:.4f} &nbsp;/&nbsp; threshold 0.50</p>
            </div>
            """, unsafe_allow_html=True)
            if st.session_state.get("run_dir"):
                st.caption(f"기록 저장: {st.session_state['run_dir']}")

        # ── Deep Analysis Report (하단 상세 리포트) ──────────────────────────────
        with st.expander("🔬 Deep Analysis Report", expanded=True):
            exp_left, exp_right = st.columns([1, 1], gap="medium")
            
            with exp_left:
                st.markdown('<p class="section-label">🔍 Visual Heatmap</p>', unsafe_allow_html=True)
                # 상대방 코드의 원본 이미지 출력 버그를 상목님의 Grad-Cam 처리 이미지 렌더링으로 전면 수정
                st.markdown(
                    f'<div style="width:100%; text-align:center;" class="image-preview">'
                    f'<img src="data:image/png;base64,{heatmap_b64}" style="width:100%; max-width:700px; height:auto; border-radius:8px;"/>'
                    f'</div>', 
                    unsafe_allow_html=True
                )
                
            with exp_right:
                st.markdown('<p class="section-label">📝 VLM Reasoning (Qwen2-VL-2B + QLoRA)</p>', unsafe_allow_html=True)
                if st.session_state["vlm_text"]:
                    st.markdown(st.session_state["vlm_text"])
                else:
                    info = vlm_info
                    if info is None:
                        st.warning(f"VLM 서버({vlm_url})에 연결할 수 없습니다. "
                                   "왼쪽 사이드바(>)에서 주소를 확인하세요.")
                    elif not info.get("ready"):
                        st.info("VLM 모델을 올리는 중입니다. 잠시 후 새로고침하세요.")
                    else:
                        st.caption(f"{info['device']} · 어댑터 {info['adapter']}"
                                   + (" · CPU면 몇 분 걸립니다" if info['device'].startswith('cpu') else ""))
                        try:
                            text = st.write_stream(vlm_client.stream(
                                st.session_state["vlm_dir"], st.session_state["vlm_meta"], vlm_url))
                            st.session_state["vlm_text"] = text
                            if st.session_state.get("run_dir"):
                                save_run(st.session_state["run_name"], None, None, prob,
                                         text, st.session_state["run_dir"])
                        except Exception as e:
                            st.error(f"VLM 호출 실패: {e}")

else:
    st.session_state.pop("file_key", None)
    st.markdown(
        '<div class="upload-hint">이미지를 업로드하면 AI 위변조 여부를 분석합니다</div>',
        unsafe_allow_html=True
    )

# ── Footer ───────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="footer">MobileViT v2 &nbsp;·&nbsp; Qwen2-VL-2B QLoRA &nbsp;·&nbsp; Threshold 0.50</div>',
    unsafe_allow_html=True
)