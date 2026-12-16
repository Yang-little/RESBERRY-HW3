# Raspberry Pi 5 AI 自走車車道辨識、PID 控制與系統驗證（HW3）

## 📝 基本資訊
* **專題名稱**：AI 視覺車道線辨識、PID 閉迴路控制與整合驗證系統（ROVER COCKPIT AI）
* **組員姓名與學號**：[請填寫組員姓名與學號]
* **Neocities 報告連結**：https://rasberry-jester.neocities.org/RAsberry%20HW3/hw3.html
* **AI 協作分享連結 (AI Sharing Link)**：https://share.gemini.google/EzqZEK3jgcYy
* **實車跑道測試影片 (YouTube)**：https://youtube.com/shorts/F5KI_pN_QWQ
* **車載黑盒子完整錄像 (YouTube)**：https://www.youtube.com/watch?v=ojncxxF15ME

--

## 📂 專案資訊架構 (Project Structure)
```text
ai_car_hw3/
├── app.py                 # Flask 伺服器、雙影像串流、ARMING/RUN/LOST 狀態機與 API
├── lane_detector.py       # 六點 ROI、自適應二值化、HSV 與旋轉矩形抗反光、單線 Fallback
├── pid_controller.py      # CTE PID 轉向控制（含微分項低通濾波與抗飽和）
├── motor_control.py       # 四輪差速控制與 I2C Threading Lock 保護
├── blackbox_logger.py     # 黑盒子同步紀錄（輸出 run.csv、events.log 與疊加影片）
├── LOBOROBOT2.py          # PCA9685 PWM 馬達與雲台伺服驅動函式庫
├── templates/
│   └── index.html         # ROVER COCKPIT AI 即時監控、遙控與 PID 調參網頁介面
├── logs/
│   ├── telemetry_log.csv  # 實測黑盒子遙測數據（CTE、信心度、PWM、FPS、事件）
│   └── events.log         # 系統事件紀錄檔
├── docs/
│   ├── hw3.html           # Neocities 網頁報告原始碼備份
│   ├── before_glare.jpg   # 改善前：木地板反光與壓中線 LOST 截圖
│   └── after_lane.jpg     # 改善後：穩定雙線中點追蹤截圖
└── README.md              # 專案說明與重現測試 SOP
