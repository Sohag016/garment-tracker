# 🧵 Garment Worker Tracking · AI Analytics Dashboard

An AI-powered SaaS analytics dashboard for garment factory floors that uses **YOLO11-Pose** and **ByteTrack** to track workers, measure hand movement, and calculate real-time productivity.

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://sohag016-garment-tracker-app-9m7pgl.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/YOLO11-Pose-00FFFF?style=for-the-badge)](https://github.com/ultralytics/ultralytics)

---

## 🌐 Live App
Try the deployed dashboard here:  
👉 **[https://sohag016-garment-tracker-app-9m7pgl.streamlit.app/](https://sohag016-garment-tracker-app-9m7pgl.streamlit.app/)**

---

## ✨ Key Features
- **Modern Dark SaaS UI:** Glassmorphism dark theme with a responsive top navigation bar and animated AI loading states.
- **Unified Video Upload & Analysis:** Single dashed upload card with instant video preview, active model metadata, and an integrated **Start AI Analysis** button.
- **Pose Estimation & Multi-Object Tracking:** Powered by **YOLO11-Pose** (`n/s/m/l`) and **ByteTrack** to monitor worker presence, working time, idle time, and hand movement.
- **7 Interactive Analytics Views:**
  - 📊 **Overview:** KPI cards, working vs. idle charts, hand movement breakdown, and worker leaderboard.
  - 🎬 **Video:** Play the annotated output video with live working/idle labels and hand trails.
  - 👷 **Worker Detail:** Individual productivity gauge, segment table, and hand movement stats.
  - ⏱ **Timeline:** Gantt-style activity timeline showing present vs. working segments.
  - 🔥 **Heatmap:** 2D hand-movement density heatmap overlaid on the first video frame.
  - 🔀 **Merge IDs:** Combine fragmented ByteTrack IDs belonging to the same worker with suggested pairs.
  - 📥 **Export:** Download results as **JSON**, **CSV**, **Excel (.xlsx)**, or **Annotated MP4**.
- **Persistent History (`SQLite`):** Automatically saves analysis reports and metadata to `history.db` so past runs can be reviewed, reloaded, or deleted.
- **Configurable Settings:** Adjust YOLO model, confidence threshold, image size, frame stride, movement threshold, and productivity grading bands from the top utility bar.

---

## 🛠️ Tech Stack
- **Frontend / Web App:** Streamlit, Plotly, Custom CSS
- **Computer Vision & AI:** Ultralytics YOLO11-Pose, ByteTrack, PyTorch, OpenCV (`opencv-python-headless`)
- **Data Processing & Storage:** Pandas, OpenPyXL, Pillow, SQLite (`history.db`)

---

## 📁 Project Structure
```text
garment-tracker/
├── .streamlit/
│   └── config.toml        # Streamlit server & UI configuration
├── app.py                 # Main SaaS dashboard & UI logic
├── tracker.py             # YOLO11-pose + ByteTrack video processing engine
├── requirements.txt       # Python dependencies
├── packages.txt           # Linux system dependencies for OpenCV
├── Dockerfile             # Container configuration
└── README.md              # Project documentation
