# 🕵️ Deepfake Face Detector

Upload a face image and get a deepfake probability score based on image signal heuristics. No API keys, no ML model downloads.

## Features
- FFT frequency domain analysis
- Color channel consistency check
- Noise pattern anomaly detection
- Edge coherence scoring
- Visual signal breakdown chart

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Note
Educational demo using heuristics. For production use, consider FaceForensics++ or EfficientNet-based DFDC models.
