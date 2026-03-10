# 📊 Data, Signal & Image Analysis Dashboard
**Final Project — Introduction to Data, Signal & Image Analysis**

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

### 3. Open in browser
Streamlit will automatically open: **http://localhost:8501**

---

## 📦 What's Inside

| File | Purpose |
|------|---------|
| `app.py` | Main Streamlit application |
| `requirements.txt` | Python dependencies |

---

## 🎯 Features

### 🎵 Signal Analysis Tab
- **Waveform** — Amplitude vs Time plot
- **FFT Spectrum** — Frequency content via Fast Fourier Transform
- **Power Spectral Density** — Welch's method
- **Spectrogram** — Time-frequency heatmap (STFT)
- **Statistics** — Duration, Sample Rate, RMS, Peak, Crest Factor, ZCR
- **Demo signals** — Sine, Square, Sawtooth, Noise, Chirp, Mixed

### 🖼️ Image Analysis Tab
- **9 Filters** — Grayscale, Blur, Sharpen, Edge Detection, Emboss, Invert, Sepia, Brightness, Contrast
- **RGB Histogram** — Per-channel pixel intensity distribution
- **Intensity Profile** — Horizontal center-row scan
- **Difference View** — Compare original vs filtered
- **Statistics** — Width, Height, Brightness, Contrast, Std Dev

### 📈 Data Summary Tab
- Amplitude distribution histogram
- Grayscale luminance heatmap
- Combined statistical report

---

## 🧠 Concepts Covered

| Topic | Techniques Used |
|-------|----------------|
| Signal Processing | FFT, Hann Window, Welch PSD, STFT Spectrogram |
| Image Processing | Convolution Kernels, Color Space, Histogram Analysis |
| Data Analysis | Descriptive Stats, RMS, Crest Factor, Zero Crossing Rate |

---

## 🛠️ Libraries Used
- **NumPy** — Array operations & math
- **SciPy** — FFT, signal processing, spectrogram
- **Matplotlib** — All visualizations
- **Pillow (PIL)** — Image loading & filtering
- **Streamlit** — Web app framework
