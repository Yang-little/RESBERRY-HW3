# blackbox_logger.py
import csv
import logging
import queue
import threading
from datetime import datetime
from pathlib import Path
import cv2

FIELDS = [
    "frame_id",
    "timestamp",
    "brightness",
    "white_ratio",
    "roi_white_pixels",
    "left_x",
    "right_x",
    "lane_width",
    "lane_mode",
    "confidence",
    "error",
    "dt",
    "p_term",
    "i_term",
    "d_term",
    "steering",
    "left_pwm",
    "right_pwm",
    "fps",
    "process_ms",
    "i2c_ms",
    "mode",
    "event",
]


class BlackboxLogger:
    def __init__(self, base_dir="logs", frame_size=(640, 480), video_fps=15.0):
        self.base_dir = Path(base_dir)
        self.frame_size = frame_size
        self.video_fps = video_fps

        self.recording = False
        self.run_dir = None
        self._queue = queue.Queue(maxsize=90)
        self._worker_thread = None
        self._csv_file = None
        self._writer = None
        self._video_writer = None
        self._logger = None

    def start(self):
        if self.recording:
            return str(self.run_dir)

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.base_dir / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._csv_file = open(
            self.run_dir / "run.csv", "w", newline="", encoding="utf-8-sig"
        )
        self._writer = csv.DictWriter(self._csv_file, fieldnames=FIELDS)
        self._writer.writeheader()

        # 獨立 event logger
        self._logger = logging.getLogger(f"blackbox_{run_id}")
        self._logger.setLevel(logging.INFO)
        fh = logging.FileHandler(self.run_dir / "events.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self._logger.addHandler(fh)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._video_writer = cv2.VideoWriter(
            str(self.run_dir / "video.mp4"), fourcc, self.video_fps, self.frame_size
        )

        self.recording = True
        self._worker_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._worker_thread.start()
        self.log_event("RECORDING_STARTED")
        return str(self.run_dir)

    def _writer_loop(self):
        while self.recording or not self._queue.empty():
            try:
                item_type, payload = self._queue.get(timeout=0.2)
                if item_type == "data":
                    row, frame = payload
                    if self._writer:
                        self._writer.writerow({k: row.get(k, "") for k in FIELDS})
                    if self._video_writer is not None and frame is not None:
                        self._video_writer.write(frame)
                elif item_type == "event":
                    if self._logger:
                        self._logger.warning(payload)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[Blackbox Writer Error] {e}")

        # 收尾存檔
        if self._csv_file:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
        if self._video_writer:
            self._video_writer.release()
            self._video_writer = None
        if self._logger:
            for h in list(self._logger.handlers):
                h.close()
                self._logger.removeHandler(h)
            self._logger = None

    def record(self, data_dict, overlay_frame=None):
        if not self.recording:
            return
        try:
            frame_copy = overlay_frame.copy() if overlay_frame is not None else None
            self._queue.put_nowait(("data", (data_dict, frame_copy)))
        except queue.Full:
            # 佇列滿時寧可略過紀錄也不阻塞即時控制
            pass

    def log_event(self, message):
        if not self.recording or not message:
            return
        try:
            self._queue.put_nowait(("event", message))
        except queue.Full:
            pass

    def stop(self):
        if not self.recording:
            return None
        self.log_event("RECORDING_STOPPED")
        self.recording = False
        if self._worker_thread:
            self._worker_thread.join(timeout=3.0)
        return str(self.run_dir)