# 先在終端機下載
# !pip install opencv-python numpy scikit-learn matplotlib streamlit

import streamlit as st
import cv2
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# ────────────────────────────────
# 工具函式
# ────────────────────────────────

def load_images(uploaded_files):
    """讀取使用者上傳的照片，回傳合併後的像素陣列"""
    all_pixels = []
    previews = []
    for file in uploaded_files:
        img_array = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        previews.append(img)
        pixels = img.reshape(-1, 3)
        
        # 隨機抽 10% 的像素
        sample_size = len(pixels) // 10
        idx = np.random.choice(len(pixels), sample_size, replace=False)
        all_pixels.append(pixels[idx])
        
    return np.vstack(all_pixels), previews

def run_elbow(pixels, max_k=10):
    """跑肘部法，回傳每個 K 的 Inertia 清單"""
    inertias = []
    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, n_init=5, random_state=42)
        km.fit(pixels)
        inertias.append(km.inertia_)
    return inertias

def auto_best_k(inertias):
    """用二階差分自動找手肘位置"""
    diffs2 = np.diff(np.diff(inertias))
    return int(np.argmax(diffs2) + 2)

def run_kmeans(pixels, k):
    """用選定的 K 做最終分群"""
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(pixels)
    return km

def plot_elbow(inertias, best_k):
    """畫肘部法曲線"""
    fig, ax = plt.subplots(figsize=(4, 2))
    ax.plot(range(1, len(inertias) + 1), inertias,
            marker='o', color='steelblue', linewidth=2)
    ax.axvline(x=best_k, color='tomato', linestyle='--', label=f'K = {best_k}')
    ax.set_xlabel("K value", fontsize=8)
    ax.set_ylabel("Inertia", fontsize=8)
    ax.set_title("Elbow Method", fontsize=10)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_swatches(centroids):
    """畫色卡"""
    k = len(centroids)
    fig, axes = plt.subplots(1, k, figsize=(k * 0.5, 0.75))
    if k == 1:
        axes = [axes]
    for ax, color in zip(axes, centroids):
        ax.set_facecolor(color / 255.0)
        ax.set_xticks([])
        ax.set_yticks([])
        hex_c = '#{:02x}{:02x}{:02x}'.format(*color)
        ax.set_xlabel(hex_c, fontsize=5)
    plt.tight_layout()
    return fig

def plot_pie(kmeans, total_pixels):
    """畫色彩佔比圓餅圖"""
    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_.astype(int)
    k = len(centroids)

    counts = [np.sum(labels == i) for i in range(k)]
    colors = [c / 255.0 for c in centroids]
    hex_labels = ['#{:02x}{:02x}{:02x}'.format(*c) for c in centroids]

    fig, ax = plt.subplots(figsize=(2, 2))
    ax.pie(counts, labels=hex_labels, colors=colors,
           autopct='%1.1f%%', startangle=140, textprops={'fontsize': 7})
    ax.set_title("Color Distribution", fontsize=8)
    plt.tight_layout()
    return fig


# ────────────────────────────────
# Streamlit 介面
# ────────────────────────────────

st.set_page_config(page_title="色彩分析", page_icon="🎨", layout="wide")
st.title("🎨色彩趨勢分析系統")
st.caption("上傳喜歡的照片，用 K-Means 提取主色調")

# 側邊欄
with st.sidebar:
    st.header("參數設定")
    mode = st.radio("K 值模式", ["自動肘部法", "手動選擇"])
    if mode == "手動選擇":
        K = st.slider("K 值（顏色數量）", min_value=2, max_value=10, value=5)
    show_elbow = st.checkbox("顯示肘部法圖表", value=True)

# 主頁面：上傳照片
uploaded = st.file_uploader(
    "上傳照片（可多選）",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if not uploaded:
    st.info("請上傳至少一張照片開始分析")
    st.stop()

# 讀取照片
with st.spinner("讀取照片中..."):
    pixels, previews = load_images(uploaded)

# 顯示上傳的照片預覽
st.subheader("上傳的照片")
cols = st.columns(len(previews))
for col, img in zip(cols, previews):
    col.image(img, width=150)

st.divider()

# 跑肘部法
with st.spinner("計算中..."):
    inertias = run_elbow(pixels)
    auto_k = auto_best_k(inertias)

if mode == "自動肘部法":
    K = auto_k
    st.sidebar.success(f"自動選定 K = {K}")

# 顯示肘部法圖表
if show_elbow:
    st.subheader("肘部法分析")
    st.pyplot(plot_elbow(inertias, K), use_container_width=False)

st.divider()

# 正式執行 K-Means
with st.spinner(f"用 K={K} 進行色彩分群..."):
    kmeans = run_kmeans(pixels, K)
    centroids = kmeans.cluster_centers_.astype(int)

# 顯示結果
st.subheader(f"提取的 {K} 個主色")
st.pyplot(plot_swatches(centroids), use_container_width=False)

st.subheader("色彩佔比")
st.pyplot(plot_pie(kmeans, len(pixels)), use_container_width=False)