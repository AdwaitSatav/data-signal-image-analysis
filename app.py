"""
=============================================================
 Introduction to Data, Signal & Image Analysis
 Final Project — Streamlit Dashboard
=============================================================
 Run with:
     streamlit run app.py
=============================================================
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.io import wavfile
from PIL import Image, ImageFilter, ImageEnhance
import io
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Data, Signal & Image Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f1a; }
    .block-container { padding: 2rem 2rem; }
    h1 { color: #a78bfa; font-size: 2.2rem !important; }
    h2 { color: #67e8f9; }
    h3 { color: #fbbf24; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: #1e1e2e;
        border-radius: 8px;
        color: #94a3b8;
        font-weight: 600;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: #7c3aed !important;
        color: white !important;
    }
    .metric-card {
        background: #1e1e2e;
        border: 1px solid #2d2d44;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    .metric-value { font-size: 1.6rem; font-weight: 700; color: #67e8f9; }
    .metric-label { font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HELPER — DARK MATPLOTLIB STYLE
# ─────────────────────────────────────────────
def dark_fig(figsize=(12, 4)):
    fig = plt.figure(figsize=figsize, facecolor="#0f0f1a")
    return fig

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor("#1a1a2e")
    ax.tick_params(colors="#64748b", labelsize=8)
    ax.spines[:].set_color("#2d2d44")
    if title:  ax.set_title(title,  color="#94a3b8", fontsize=10, pad=8)
    if xlabel: ax.set_xlabel(xlabel, color="#64748b", fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, color="#64748b", fontsize=8)
    ax.grid(color="#2d2d44", linewidth=0.5, linestyle="--", alpha=0.6)

# ═══════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📊 IDSA PROJECT")
    st.markdown("*Introduction to Data, Signal & Image Analysis*")
    st.divider()
    st.markdown("### 📁 Upload Files")
    audio_file = st.file_uploader("🎵 Audio File", type=["wav", "mp3", "ogg"])
    image_file = st.file_uploader("🖼️ Image File", type=["png", "jpg", "jpeg", "bmp", "webp"])
    st.divider()
    st.markdown("### ⚡ Demo Generator")
    demo_signal = st.selectbox("Signal Type", ["Sine Wave", "Square Wave", "Sawtooth", "White Noise", "Chirp", "Mixed"])
    demo_freq   = st.slider("Base Frequency (Hz)", 1, 50, 5)
    demo_dur    = st.slider("Duration (sec)", 1, 5, 2)
    gen_signal  = st.button("▶ Generate Demo Signal", use_container_width=True)
    st.divider()
    st.caption("Built with Python · NumPy · SciPy · Matplotlib · PIL")

# ═══════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════
st.markdown("# 📊 Data, Signal & Image Analysis Dashboard")
st.markdown("Upload your files or generate demo signals to explore waveforms, spectra, filters and statistics.")
st.divider()

# ═══════════════════════════════════════════════════════════
#  SIGNAL GENERATION HELPERS
# ═══════════════════════════════════════════════════════════
def generate_signal(kind, freq, duration, sr=8000):
    """Generate synthetic audio signals for demo purposes."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    if kind == "Sine Wave":
        y = np.sin(2 * np.pi * freq * t)
    elif kind == "Square Wave":
        y = signal.square(2 * np.pi * freq * t)
    elif kind == "Sawtooth":
        y = signal.sawtooth(2 * np.pi * freq * t)
    elif kind == "White Noise":
        y = np.random.randn(len(t))
    elif kind == "Chirp":
        y = signal.chirp(t, f0=freq, f1=freq * 10, t1=duration, method="linear")
    elif kind == "Mixed":
        y = (np.sin(2 * np.pi * freq * t) +
             0.5 * np.sin(2 * np.pi * freq * 3 * t) +
             0.25 * np.sin(2 * np.pi * freq * 7 * t))
        y /= np.max(np.abs(y))  # normalize
    return t, y, sr


def load_wav(uploaded):
    """Load WAV from uploaded file. Returns (t, samples, sample_rate)."""
    sr, data = wavfile.read(uploaded)
    # Convert to float mono
    if data.ndim == 2:
        data = data.mean(axis=1)
    data = data.astype(np.float32)
    if data.max() > 1.0:
        data /= np.iinfo(np.int16).max  # normalize int16
    t = np.arange(len(data)) / sr
    return t, data, sr

# ═══════════════════════════════════════════════════════════
#  SIGNAL ANALYSIS FUNCTIONS
# ═══════════════════════════════════════════════════════════
def compute_fft(samples, sr):
    """Compute FFT magnitude spectrum."""
    N = len(samples)
    window = np.hanning(N)          # Hann window to reduce spectral leakage
    Y = fft(samples * window)
    freqs = fftfreq(N, d=1/sr)
    # Keep only positive frequencies
    half = N // 2
    return freqs[:half], np.abs(Y[:half]) * 2 / N


def compute_spectrogram(samples, sr):
    """Compute STFT-based spectrogram using scipy."""
    f, t_spec, Sxx = signal.spectrogram(samples, fs=sr, nperseg=256, noverlap=128)
    Sxx_db = 10 * np.log10(Sxx + 1e-10)  # Convert to dB
    return f, t_spec, Sxx_db


def signal_stats(samples, sr):
    """Compute basic descriptive statistics for a signal."""
    duration = len(samples) / sr
    rms      = np.sqrt(np.mean(samples ** 2))
    peak     = np.max(np.abs(samples))
    crest    = peak / rms if rms > 0 else 0
    # Zero crossing rate
    zcr = np.sum(np.diff(np.sign(samples)) != 0) / len(samples)
    return {
        "Duration (s)":    f"{duration:.3f}",
        "Sample Rate":     f"{sr:,}",
        "Samples":         f"{len(samples):,}",
        "RMS Energy":      f"{rms:.5f}",
        "Peak Amplitude":  f"{peak:.5f}",
        "Crest Factor":    f"{crest:.3f}",
        "Zero Cross Rate": f"{zcr:.5f}",
    }

# ═══════════════════════════════════════════════════════════
#  IMAGE ANALYSIS FUNCTIONS
# ═══════════════════════════════════════════════════════════
def image_stats(img: Image.Image):
    """Compute per-channel and global image statistics."""
    arr = np.array(img.convert("RGB")).astype(np.float32)
    gray = 0.299*arr[:,:,0] + 0.587*arr[:,:,1] + 0.114*arr[:,:,2]
    stats = {
        "Width (px)":      img.width,
        "Height (px)":     img.height,
        "Channels":        len(img.getbands()),
        "Mean Brightness": f"{gray.mean():.2f}",
        "Std Dev":         f"{gray.std():.2f}",
        "Min Intensity":   f"{gray.min():.0f}",
        "Max Intensity":   f"{gray.max():.0f}",
        "Contrast Range":  f"{gray.max() - gray.min():.0f}",
    }
    return stats, arr


def apply_filter(img: Image.Image, filter_name: str, amount: float = 1.0):
    """Apply a named filter/transformation to a PIL Image."""
    if filter_name == "Grayscale":
        return img.convert("L").convert("RGB")
    elif filter_name == "Gaussian Blur":
        return img.filter(ImageFilter.GaussianBlur(radius=amount * 3))
    elif filter_name == "Sharpen":
        enhancer = ImageEnhance.Sharpness(img)
        return enhancer.enhance(1 + amount * 3)
    elif filter_name == "Edge Detection":
        return img.convert("L").filter(ImageFilter.FIND_EDGES).convert("RGB")
    elif filter_name == "Emboss":
        return img.filter(ImageFilter.EMBOSS)
    elif filter_name == "Invert":
        arr = np.array(img)
        return Image.fromarray(255 - arr)
    elif filter_name == "Sepia":
        arr = np.array(img.convert("RGB")).astype(np.float32)
        r = np.clip(arr[:,:,0]*0.393 + arr[:,:,1]*0.769 + arr[:,:,2]*0.189, 0, 255)
        g = np.clip(arr[:,:,0]*0.349 + arr[:,:,1]*0.686 + arr[:,:,2]*0.168, 0, 255)
        b = np.clip(arr[:,:,0]*0.272 + arr[:,:,1]*0.534 + arr[:,:,2]*0.131, 0, 255)
        return Image.fromarray(np.stack([r,g,b], axis=2).astype(np.uint8))
    elif filter_name == "Brightness":
        return ImageEnhance.Brightness(img).enhance(1 + amount)
    elif filter_name == "Contrast":
        return ImageEnhance.Contrast(img).enhance(1 + amount)
    elif filter_name == "Median Blur":
        return img.filter(ImageFilter.MedianFilter(size=5))
    else:
        return img


def draw_rgb_histogram(arr):
    """Draw overlapping RGB histograms on a dark figure."""
    fig, ax = plt.subplots(figsize=(8, 3), facecolor="#0f0f1a")
    style_ax(ax, "RGB Histogram", "Pixel Intensity (0–255)", "Frequency")
    colors = [("#ef4444","R"), ("#22c55e","G"), ("#3b82f6","B")]
    for i, (color, label) in enumerate(colors):
        hist, bins = np.histogram(arr[:,:,i].ravel(), bins=128, range=(0,255))
        ax.fill_between(bins[:-1], hist, alpha=0.5, color=color, label=label)
        ax.plot(bins[:-1], hist, color=color, linewidth=0.8)
    ax.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white")
    fig.tight_layout()
    return fig

# ═══════════════════════════════════════════════════════════
#  PLOT SIGNAL (waveform + FFT + spectrogram)
# ═══════════════════════════════════════════════════════════
def plot_signal_analysis(t, samples, sr):
    fig = plt.figure(figsize=(14, 9), facecolor="#0f0f1a")
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

    # 1. Waveform (full width)
    ax1 = fig.add_subplot(gs[0, :])
    style_ax(ax1, "① Waveform — Amplitude vs Time", "Time (s)", "Amplitude")
    ax1.plot(t, samples, color="#7c3aed", linewidth=0.8, alpha=0.9)
    ax1.axhline(0, color="#ffffff22", linewidth=0.5)
    ax1.set_xlim(t[0], t[-1])

    # 2. FFT Spectrum
    freqs, magnitudes = compute_fft(samples, sr)
    peak_freq = freqs[np.argmax(magnitudes)]
    ax2 = fig.add_subplot(gs[1, 0])
    style_ax(ax2, "② FFT Frequency Spectrum", "Frequency (Hz)", "Magnitude")
    ax2.fill_between(freqs, magnitudes, color="#06b6d4", alpha=0.6)
    ax2.plot(freqs, magnitudes, color="#67e8f9", linewidth=0.8)
    ax2.axvline(peak_freq, color="#fbbf24", linewidth=1.2, linestyle="--",
                label=f"Peak: {peak_freq:.1f} Hz")
    ax2.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white")

    # 3. Power Spectral Density
    f_psd, psd = signal.welch(samples, fs=sr, nperseg=min(256, len(samples)//4))
    ax3 = fig.add_subplot(gs[1, 1])
    style_ax(ax3, "③ Power Spectral Density (Welch)", "Frequency (Hz)", "Power/Hz (dB)")
    ax3.semilogy(f_psd, psd, color="#a78bfa", linewidth=1.2)
    ax3.fill_between(f_psd, psd, alpha=0.3, color="#7c3aed")

    # 4. Spectrogram (full width)
    ax4 = fig.add_subplot(gs[2, :])
    style_ax(ax4, "④ Spectrogram — Time × Frequency × Amplitude", "Time (s)", "Frequency (Hz)")
    f_s, t_s, Sxx = compute_spectrogram(samples, sr)
    im = ax4.pcolormesh(t_s, f_s, Sxx, shading="gouraud", cmap="inferno")
    fig.colorbar(im, ax=ax4, label="Power (dB)", pad=0.01)

    return fig, peak_freq

# ═══════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["🎵  Signal Analysis", "🖼️  Image Analysis", "📈  Data Summary"])

# ─────────────────────────────────────────────
#  TAB 1 — SIGNAL ANALYSIS
# ─────────────────────────────────────────────
with tab1:
    st.markdown("## 🎵 Signal Analysis")
    st.markdown("Visualize **waveform**, **FFT spectrum**, **PSD**, and **spectrogram** of audio signals.")

    t, samples, sr = None, None, None

    # Load from uploaded WAV
    if audio_file is not None:
        try:
            t, samples, sr = load_wav(audio_file)
            st.success(f"✅ Loaded: `{audio_file.name}` — {len(samples):,} samples @ {sr:,} Hz")
            st.audio(audio_file)
        except Exception as e:
            st.error(f"Could not read audio: {e}. Please upload a WAV file.")

    # Or generate demo
    if gen_signal or (audio_file is None):
        label = f"{demo_signal} @ {demo_freq} Hz" if audio_file is None else None
        if label:
            t, samples, sr = generate_signal(demo_signal, demo_freq, demo_dur)
            st.info(f"⚡ Demo signal: **{demo_signal}** · {demo_freq} Hz · {demo_dur}s")

    if t is not None and samples is not None:
        # Stats row
        stats = signal_stats(samples, sr)
        cols = st.columns(len(stats))
        for col, (k, v) in zip(cols, stats.items()):
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{v}</div>
                <div class="metric-label">{k}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")

        # Main plots
        with st.spinner("Computing FFT & Spectrogram..."):
            fig, peak_freq = plot_signal_analysis(t, samples, sr)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Download processed data
        st.markdown("---")
        csv_data = np.column_stack([t, samples])
        csv_bytes = io.BytesIO()
        np.savetxt(csv_bytes, csv_data, delimiter=",", header="time,amplitude", comments="")
        st.download_button("⬇ Download Signal as CSV", csv_bytes.getvalue(),
                           file_name="signal_data.csv", mime="text/csv")

# ─────────────────────────────────────────────
#  TAB 2 — IMAGE ANALYSIS
# ─────────────────────────────────────────────
with tab2:
    st.markdown("## 🖼️ Image Analysis")
    st.markdown("Apply **filters**, view **RGB histograms**, and explore **pixel-level statistics**.")

    img = None

    if image_file is not None:
        img = Image.open(image_file).convert("RGB")
        st.success(f"✅ Loaded: `{image_file.name}` — {img.width}×{img.height} px")
    else:
        st.info("ℹ️ No image uploaded — using a built-in demo image.")
        # Generate a colorful synthetic demo image
        arr_demo = np.zeros((300, 400, 3), dtype=np.uint8)
        for y in range(300):
            for x in range(400):
                arr_demo[y, x] = [
                    int(255 * x / 400),
                    int(255 * y / 300),
                    int(255 * (1 - x / 400)),
                ]
        img = Image.fromarray(arr_demo)

    if img:
        stats, arr = image_stats(img)

        # Stats row
        cols = st.columns(4)
        key_stats = list(stats.items())[:4]
        for col, (k, v) in zip(cols, key_stats):
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{v}</div>
                <div class="metric-label">{k}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")
        st.markdown("### 🎛️ Filter Controls")

        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 1])
        with col_ctrl1:
            filter_name = st.selectbox("Select Filter", [
                "None", "Grayscale", "Gaussian Blur", "Sharpen",
                "Edge Detection", "Emboss", "Invert", "Sepia",
                "Brightness", "Contrast", "Median Blur"
            ])
        with col_ctrl2:
            amount = st.slider("Filter Strength", 0.1, 2.0, 1.0, 0.1)
        with col_ctrl3:
            st.markdown("<br>", unsafe_allow_html=True)
            show_diff = st.checkbox("Show Difference", False)

        # Apply filter
        filtered = apply_filter(img, filter_name, amount) if filter_name != "None" else img

        # Display images
        col_orig, col_filt = st.columns(2)
        with col_orig:
            st.markdown("**Original**")
            st.image(img, use_container_width=True)
        with col_filt:
            st.markdown(f"**{filter_name if filter_name != 'None' else 'Original (no filter)'}**")
            if show_diff and filter_name != "None":
                diff = np.abs(np.array(img).astype(int) - np.array(filtered).astype(int)).astype(np.uint8)
                st.image(Image.fromarray(diff), use_container_width=True)
            else:
                st.image(filtered, use_container_width=True)

        # RGB Histogram
        st.markdown("### 📊 RGB Histogram")
        hist_fig = draw_rgb_histogram(arr)
        st.pyplot(hist_fig, use_container_width=True)
        plt.close(hist_fig)

        # Intensity profile
        st.markdown("### 📉 Horizontal Intensity Profile (center row)")
        gray_arr = 0.299*arr[:,:,0] + 0.587*arr[:,:,1] + 0.114*arr[:,:,2]
        mid_row = gray_arr[img.height // 2, :]
        fig_prof, ax_p = plt.subplots(figsize=(12, 2.5), facecolor="#0f0f1a")
        style_ax(ax_p, "Pixel Intensity — Center Horizontal Scan", "Pixel X", "Intensity")
        ax_p.plot(mid_row, color="#fbbf24", linewidth=1)
        ax_p.fill_between(range(len(mid_row)), mid_row, alpha=0.3, color="#fbbf24")
        ax_p.set_ylim(0, 255)
        fig_prof.tight_layout()
        st.pyplot(fig_prof, use_container_width=True)
        plt.close(fig_prof)

        # Full stats table
        with st.expander("📋 Full Image Statistics"):
            for k, v in stats.items():
                st.markdown(f"**{k}:** `{v}`")

        # Download filtered image
        buf = io.BytesIO()
        filtered.save(buf, format="PNG")
        st.download_button("⬇ Download Filtered Image", buf.getvalue(),
                           file_name="filtered_image.png", mime="image/png")

# ─────────────────────────────────────────────
#  TAB 3 — DATA SUMMARY
# ─────────────────────────────────────────────
with tab3:
    st.markdown("## 📈 Data Summary & Statistical Report")
    st.markdown("A consolidated overview of all loaded data.")

    # Signal summary
    st.markdown("### 🎵 Signal Data")
    if t is not None and samples is not None:
        stats_s = signal_stats(samples, sr)
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Descriptive Statistics**")
            for k, v in stats_s.items():
                st.markdown(f"- **{k}:** `{v}`")

        with col2:
            st.markdown("**Signal Distribution**")
            fig_dist, ax_d = plt.subplots(figsize=(5, 3), facecolor="#0f0f1a")
            style_ax(ax_d, "Amplitude Distribution", "Amplitude", "Count")
            ax_d.hist(samples, bins=60, color="#7c3aed", alpha=0.8, edgecolor="#0f0f1a")
            fig_dist.tight_layout()
            st.pyplot(fig_dist, use_container_width=True)
            plt.close(fig_dist)
    else:
        st.info("No signal loaded yet. Generate a demo or upload a WAV file.")

    st.divider()

    # Image summary
    st.markdown("### 🖼️ Image Data")
    if img is not None:
        stats_i, arr_i = image_stats(img)
        col3, col4 = st.columns(2)

        with col3:
            st.markdown("**Image Metadata & Stats**")
            for k, v in stats_i.items():
                st.markdown(f"- **{k}:** `{v}`")

        with col4:
            st.markdown("**Grayscale Intensity Heatmap**")
            gray = 0.299*arr_i[:,:,0] + 0.587*arr_i[:,:,1] + 0.114*arr_i[:,:,2]
            fig_heat, ax_h = plt.subplots(figsize=(5, 3), facecolor="#0f0f1a")
            style_ax(ax_h, "Luminance Heatmap", "", "")
            im = ax_h.imshow(gray, cmap="magma", aspect="auto")
            fig_heat.colorbar(im, ax=ax_h, label="Intensity")
            ax_h.axis("off")
            fig_heat.tight_layout()
            st.pyplot(fig_heat, use_container_width=True)
            plt.close(fig_heat)
    else:
        st.info("No image loaded yet.")

    st.divider()
    st.caption("📌 All computations use NumPy, SciPy, and PIL — standard Python scientific libraries.")
