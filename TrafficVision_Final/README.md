# TrafficVision

An integrated, interactive traffic-monitoring, congestion analysis, and AI traffic advisory Streamlit dashboard combining:
1. **Member 1 (`vehicle_detection`)**: YOLO11n vehicle detection (`car`, `motorcycle`, `bus`, `truck`).
2. **Member 2 (`vehicle_counting`)**: Multi-frame vehicle tracking (`VehicleTracker`), unique ID assignment, and category-wise counting.
3. **Member 3 (`traffic_analysis`)**: Threshold-based traffic condition classification (`LOW`, `MODERATE`, `HIGH`), interval timelines, and **simple moving-average forecasting**. *(Note: SARIMA is not implemented; only simple 3-interval moving-average estimation is used.)*
4. **Member 5 (`traffic_advisory`)**: Rule-based traffic advisory reports (with fallback engine).
5. **Upgraded Features**:
   - **`live_monitoring`**: Real-time OpenCV webcam monitoring with YOLO11n, rolling-window traffic classification, live trend chart, and timestamped event timeline.
   - **`congestion_map`**: Interactive top-view road-junction map using actual camera-frame Regions of Interest (Zones A–D), interval selector, and condition transition history.
   - **`traffic_chatbot`**: Gemini AI Traffic Chatbot inside the **Traffic Advisory** tab using the official `google-genai` SDK grounded strictly in real project data.

---

## Project Structure

```text
TrafficVision_Final/
├── app.py                   # Streamlit dashboard entry point (6 tabs)
├── pipeline.py              # Recorded-video pipeline (detection -> tracking -> analysis -> zones -> advisory)
├── dashboard_components.py  # Pastel theme CSS, Altair charts, CSV/JSON report builders
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template (GEMINI_API_KEY, GEMINI_MODEL)
├── README.md                # Setup, usage, and limitation guide
├── vehicle_detection/       # Member 1: YOLO11n detector (weights at models/yolo11n.pt)
├── vehicle_counting/        # Member 2: VehicleTracker and annotated frame rendering
├── traffic_analysis/        # Member 3: Congestion classification, timeline, and moving-average forecast
├── traffic_advisory/        # Member 5: Advisory engine and configuration
├── live_monitoring/         # Live OpenCV webcam monitoring session manager
├── congestion_map/          # Camera-frame ROI zone metrics and interactive junction SVG map
├── traffic_chatbot/         # Gemini AI traffic chatbot service & factual context builder
├── outputs/                 # Generated uploads and annotated output videos (excluded from ZIP)
└── tests/                   # Integration, regression, and new-feature tests
```

---

## Python Version & Installation (Windows PowerShell)

- **Required Python:** Python 3.10+ (verified on Python 3.14.2).
- **YOLO Weights:** Ensure `yolo11n.pt` is present at `vehicle_detection\models\yolo11n.pt` (included in the repository; otherwise Ultralytics downloads it on first run).

```powershell
cd path\to\TrafficVision_Final
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# If script execution is blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Configure Gemini API Key (For AI Chatbot)

1. Obtain an API key from Google AI Studio.
2. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
3. Set `GEMINI_API_KEY=your_actual_key` (and optionally `GEMINI_MODEL=gemini-3.8-flash`).
4. Never commit `.env` or share your real API key. If `GEMINI_API_KEY` is not set, the dashboard and rule-based **Traffic Advisory** still work normally; only live Gemini chatbot responses require a valid key.

---

## Launch the Dashboard

```powershell
streamlit run app.py
```

---

## Using the Dashboard Features

1. **🏠 Overview**: View KPI cards for total unique vehicles, cars, buses, trucks, motorcycles, current traffic condition, average detections/frame, and most frequent vehicle category.
2. **🎬 Video Analysis**:
   - **Recorded Video Analysis**: Upload an `.mp4/.avi/.mov/.mkv/.webm` file (or check **Use sample video**), click **Process Video**, watch progress, play the annotated H.264 output video, and download it.
   - **Live Camera Monitoring**: Select **Live Camera Monitoring**, choose the camera index (default `0`), click **Start Live Monitoring** to stream real-time YOLO detections, tracking IDs, rolling-window condition updates, live trend graph, and event timeline; click **Stop Monitoring** to stop and release the camera cleanly.
3. **📊 Traffic Analytics**: Filter vehicle categories interactively and inspect the distribution donut chart, bar chart, interval volume timeline, condition breakdown, and simple 3-interval moving-average forecast.
4. **🗺️ Congestion Map**: Switch between Recorded Video or Live Camera data, choose a camera ROI zone (**All Zones**, **Zone A – Main Approach**, **Zone B – Left**, **Zone C – Right**, **Zone D – Junction Foreground**), inspect historical observation intervals, and review the condition transition sequence (e.g., `LOW → MODERATE → HIGH`).
5. **🚦 Traffic Advisory & 🤖 Gemini AI Traffic Chatbot**: Review the rule-based traffic advisory and ask questions using the 4 predefined buttons or custom text input.
6. **📄 Reports**: Download the CSV vehicle-count report and JSON analysis report generated directly from actual pipeline outputs.

---

## Limitations

- **Physical Webcam:** Live Camera Monitoring requires a local webcam accessible to OpenCV (`cv2.VideoCapture`).
- **Gemini API Key:** Natural-language chatbot replies require a valid `GEMINI_API_KEY` and internet access.
- **Forecasting:** Uses a simple 3-interval moving average (requires >= 3 observation intervals). SARIMA is not implemented.
- **Congestion Map ROIs:** Zones A–D represent pixel Regions of Interest on the single camera frame, not GPS coordinates or multi-camera intersection sensors.
- **Traffic Condition:** Thresholds (`< 5.0` = `LOW`, `5.0–11.99` = `MODERATE`, `>= 12.0` = `HIGH` detections/frame) represent camera-based traffic intensity estimates, not official road-congestion or speed measurements.

---

## Run Tests

```powershell
python -m pytest tests vehicle_detection\tests traffic_advisory\tests -v
```
