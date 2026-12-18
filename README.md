---
title: Garment Worker Tracking
emoji: 🧵
sdk: docker
app_port: 8501
---

# Garment Worker Tracking

YOLO11 Pose + ByteTrack diye video theke per-person hand movement, working/idle time.

## Local run
```bash
pip install -r requirements.txt
streamlit run app.py
```
(`ffmpeg` install thaka lagbe browser-compatible video output-er jonno.)

## Docker
```bash
docker build -t garment-tracker .
docker run -p 8501:8501 garment-tracker
# http://localhost:7860
```

## Deploy: Hugging Face Spaces (free, sobcheye shohoj)
1. huggingface.co -> New Space -> SDK: **Docker** (Blank)
2. Ei folder-er sob file Space repo-te push korun:
   ```bash
   git clone https://huggingface.co/spaces/<user>/<space>
   cp -r garment-tracker/. <space>/ && cd <space>
   git add . && git commit -m "deploy" && git push
   ```
3. Build shesh hole app live. Free CPU-te slow, GPU chaile Space settings-e GPU hardware nin
   (ar Dockerfile-er CPU torch line ta bad din).

## Deploy: VPS / Render / Railway
`docker build` + `docker run -p 7860:7860` — PORT 7860 expose korben.
