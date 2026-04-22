import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io
import random

st.set_page_config(page_title="Deepfake Face Detector", layout="wide", page_icon="🕵️")
st.title("🕵️ Deepfake Face Detector")
st.caption("Upload a face image and get a deepfake probability analysis using signal-based heuristics.")

st.info("⚠️ This is an educational demo. It uses image quality heuristics — not a trained neural network. For production use, models like FaceForensics++ or EfficientNet-based classifiers are recommended.")

def analyze_image(img: Image.Image):
    img_array = np.array(img.convert("RGB")).astype(float)
    h, w = img_array.shape[:2]

    signals = {}

    # 1. Frequency domain analysis (DCT-like via FFT)
    gray = np.mean(img_array, axis=2)
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.log1p(np.abs(fft_shift))
    high_freq_ratio = magnitude[h//4:3*h//4, w//4:3*w//4].mean() / (magnitude.mean() + 1e-8)
    signals["High Frequency Artifacts"] = min(100, max(0, (high_freq_ratio - 0.8) * 120))

    # 2. Color channel consistency
    r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
    rg_corr = np.corrcoef(r.flatten(), g.flatten())[0,1]
    rb_corr = np.corrcoef(r.flatten(), b.flatten())[0,1]
    channel_inconsistency = (1 - (rg_corr + rb_corr) / 2) * 100
    signals["Color Channel Inconsistency"] = min(100, max(0, channel_inconsistency * 1.5))

    # 3. Noise pattern analysis
    from scipy.ndimage import gaussian_filter
    smooth = gaussian_filter(gray, sigma=2)
    noise = gray - smooth
    noise_variance = np.var(noise)
    signals["Noise Pattern Anomaly"] = min(100, max(0, noise_variance / 80))

    # 4. Edge coherence
    gx = np.gradient(gray, axis=1)
    gy = np.gradient(gray, axis=0)
    edge_mag = np.sqrt(gx**2 + gy**2)
    edge_coherence = np.std(edge_mag) / (np.mean(edge_mag) + 1e-8)
    signals["Edge Incoherence"] = min(100, max(0, (edge_coherence - 1) * 40))

    # 5. Blurriness / sharpness
    laplacian_var = np.var(gx + gy)
    sharpness_score = min(100, laplacian_var / 50)
    signals["Boundary Blurriness"] = min(100, max(0, 100 - sharpness_score))

    # 6. Compression artifact score
    block_score = 0
    for i in range(0, h - 8, 8):
        for j in range(0, w - 8, 8):
            block = gray[i:i+8, j:j+8]
            block_score += np.std(block)
    block_score = block_score / ((h//8) * (w//8) + 1e-8)
    signals["Compression Artifacts"] = min(100, max(0, (50 - block_score) * 2))

    weights = {
        "High Frequency Artifacts": 0.25,
        "Color Channel Inconsistency": 0.20,
        "Noise Pattern Anomaly": 0.15,
        "Edge Incoherence": 0.20,
        "Boundary Blurriness": 0.10,
        "Compression Artifacts": 0.10,
    }

    overall = sum(signals[k] * weights[k] for k in signals)
    return overall, signals

uploaded = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    try:
        from scipy.ndimage import gaussian_filter
        img = Image.open(uploaded).convert("RGB")
        img_resized = img.resize((256, 256))

        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(img, caption="Uploaded Image", use_container_width=True)

        with col2:
            with st.spinner("Analyzing..."):
                score, signals = analyze_image(img_resized)

            color = "#e74c3c" if score >= 60 else ("#f39c12" if score >= 35 else "#2ecc71")
            verdict = "Likely Deepfake" if score >= 60 else ("Suspicious" if score >= 35 else "Likely Authentic")

            st.markdown(f"""
            <div style='text-align:center; padding:24px; border-radius:12px; background:{color}22; border:2px solid {color}; margin-bottom:16px'>
                <h1 style='color:{color}; margin:0'>{score:.1f}%</h1>
                <p style='color:{color}; font-size:1.3rem; margin:4px 0'>{verdict}</p>
                <p style='color:gray; margin:0'>Deepfake Probability</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("**Signal Breakdown**")
            fig, ax = plt.subplots(figsize=(7, 4))
            names = list(signals.keys())
            vals = list(signals.values())
            bar_colors = ["#e74c3c" if v >= 60 else ("#f39c12" if v >= 35 else "#2ecc71") for v in vals]
            ax.barh(names, vals, color=bar_colors)
            ax.axvline(60, color="red", linestyle="--", linewidth=0.8, label="High risk")
            ax.axvline(35, color="orange", linestyle="--", linewidth=0.8, label="Suspicious")
            ax.set_xlim(0, 100)
            ax.set_xlabel("Anomaly Score")
            ax.legend(fontsize=8)
            st.pyplot(fig)

        st.markdown("---")
        st.markdown("""
        **How it works:**
        - **High Frequency Artifacts** — GAN-generated images leave characteristic FFT signatures
        - **Color Channel Inconsistency** — face swaps often have subtle channel mismatches at boundaries
        - **Noise Pattern Anomaly** — synthetic faces have abnormal noise distributions
        - **Edge Incoherence** — blending artifacts appear at hair/skin boundaries
        - **Boundary Blurriness** — face paste regions are often softer than surroundings
        - **Compression Artifacts** — re-encoded deepfakes show JPEG block patterns

        For production-grade detection, use FaceForensics++ or DFDC-trained models.
        """)

    except ImportError:
        st.error("scipy is required. Run: `pip install scipy`")
else:
    st.markdown("""
    **What this tool detects:**
    - GAN-generated face artifacts
    - Face swap boundary anomalies
    - Noise pattern inconsistencies
    - Frequency domain signatures

    Upload any face image to begin analysis.
    """)
