# app.py
from datetime import datetime
import threading
import time
import cv2
from flask import Flask, Response, jsonify, render_template, request
from libcamera import Transform
from picamera2 import Picamera2

from blackbox_logger import BlackboxLogger
from lane_detector import LaneDetector
from motor_control import MotorController
from pid_controller import PIDController

app = Flask(__name__)

# 1. 初始化硬體與核心模組
motor = MotorController()
# 室內偏暗：白色閾值調低，讓暗一點的白膠帶也能通過；曝光見下方 CAMERA_CONTROLS
detector = LaneDetector(white_thresh=140, max_sat=65, roi_top=0.62, estimated_lane_width=320)
# max_output 縮小 + motor.steer() 的內側輪下限，避免麥克納姆輪急轉打滑
pid = PIDController(kp=0.20, ki=0.0, kd=0.02, max_output=28.0)
blackbox = BlackboxLogger(base_dir="logs", frame_size=(640, 480), video_fps=15.0)

picam2 = Picamera2()
cam_config = picam2.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    transform=Transform(hflip=True, vflip=True),
)
picam2.configure(cam_config)
picam2.start()

# --- 曝光 / 白平衡控制 (寫在 start() 之後、預熱之前) ---
# 木地板反光過曝時，自動測光會把整片地板拉成白色，導致白線閾值失效。
# 室內偏暗，先只降 -0.5 檔；若還太暗改 0，反而太亮再改 -1.0 / -1.5。
CAMERA_CONTROLS = {
    "AeEnable": True,
    "ExposureValue": -0.5,
    "AwbEnable": True,   # 若仍嚴重偏綠，可改 False 並加 "ColourGains": (1.0, 1.0) 微調
}

# 若自動曝光仍壓不下來 / 暗場不夠亮，改用手動固定快門與增益 (最穩)：
# CAMERA_CONTROLS = {
#     "AeEnable": False,
#     "ExposureTime": 15000,    # 微秒，暗場可調 10000 ~ 20000
#     "AnalogueGain": 2.0,      # 雜訊太多就降回 1.0 ~ 1.5
#     "AwbEnable": True,
# }

try:
    picam2.set_controls(CAMERA_CONTROLS)
    print(f"相機控制已套用: {CAMERA_CONTROLS}")
except Exception as e:
    print(f"[警告] 無法套用相機控制 ({e})，請檢查 picamera2 / 感光模組支援")

print("等待相機預熱 2 秒...")
time.sleep(2.0)

# 2. 系統狀態控制變數
state_lock = threading.Lock()
state = {
    "mode": "MANUAL",        # MANUAL 或 AUTO
    "base_speed": 26,        # 自動駕駛基礎速度 (麥克納姆輪易打滑，先從 25~28 開始)
    "manual_speed": 45,      # 手動遙控速度
    "memory_sec": 0.4,       # 丟線記憶時間 (秒)
    "failsafe_sec": 1.0,     # 連續丟線超過幾秒自動停車
    "recording": False,
    "run_dir": "",
    "fps": 0.0,
    "error": 0.0,
    "steering": 0.0,
    "lane_mode": "NONE",
    "confidence": 0.0,
    "left_pwm": 0.0,
    "right_pwm": 0.0,
    "event": "",
    "reset_tracking": False,   # 切到 AUTO 時通知工作執行緒重置丟線計時
}

print(
    f"[CONFIG] base_speed={state['base_speed']} max_output={pid.max_output} "
    f"white_thresh={detector.white_thresh} max_sat={detector.max_sat} "
    f"exposure={CAMERA_CONTROLS.get('ExposureValue', 'manual')}"
)

frame_lock = threading.Lock()
raw_frame_bytes = None
lane_frame_bytes = None


def vision_and_control_worker():
    global raw_frame_bytes, lane_frame_bytes

    frame_id = 0
    prev_time = time.time()
    fps_ema = 0.0

    last_valid_time = time.time()
    last_valid_steering = 0.0

    while True:
        loop_start = time.perf_counter()
        try:
            frame_rgb = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            frame_id += 1

            # 計算即時 FPS
            now = time.time()
            loop_dt = now - prev_time
            prev_time = now
            if loop_dt > 0:
                inst_fps = 1.0 / loop_dt
                fps_ema = 0.85 * fps_ema + 0.15 * inst_fps if fps_ema > 0 else inst_fps

            # 剛切到 AUTO 時重置丟線計時，避免第一幀就誤判成 Fail-safe 停車
            with state_lock:
                if state["reset_tracking"]:
                    last_valid_time = now
                    last_valid_steering = 0.0
                    state["reset_tracking"] = False

            # 執行車道線偵測
            det = detector.detect(frame_bgr, frame_id=frame_id)
            overlay = det["overlay"]
            event = det["event"]

            with state_lock:
                mode = state["mode"]
                base_speed = state["base_speed"]
                memory_sec = state["memory_sec"]
                failsafe_sec = state["failsafe_sec"]

            dt_pid = 0.0
            p_term = i_term = d_term = 0.0
            steering = 0.0
            left_pwm = motor.last_left_pwm
            right_pwm = motor.last_right_pwm
            i2c_ms = motor.last_i2c_ms

            # 自動駕駛控制邏輯
            if mode == "AUTO":
                if det["error"] is not None and det["confidence"] >= 0.45:
                    steering, dt_pid, p_term, i_term, d_term = pid.compute(det["error"])
                    last_valid_time = now
                    last_valid_steering = steering
                    left_pwm, right_pwm, i2c_ms, _ = motor.steer(base_speed, steering)
                else:
                    lost_duration = now - last_valid_time
                    if lost_duration <= memory_sec:
                        # 丟線補償 (沿用前 0.4 秒轉向，並微幅降速)
                        steering = last_valid_steering
                        event = f"LANE_MEMORY_{lost_duration:.2f}s"
                        left_pwm, right_pwm, i2c_ms, _ = motor.steer(base_speed * 0.85, steering)
                    elif lost_duration <= failsafe_sec:
                        # 降速待機
                        steering = 0.0
                        event = f"LOW_CONF_SLOW_{lost_duration:.2f}s"
                        left_pwm, right_pwm, i2c_ms, _ = motor.steer(base_speed * 0.5, 0.0)
                    else:
                        # 超過安全逾時 -> Fail-safe 停車
                        steering = 0.0
                        event = "FAILSAFE_STOP_LANE_LOST"
                        motor.stop()
                        left_pwm, right_pwm = 0.0, 0.0

            process_ms = round((time.perf_counter() - loop_start) * 1000.0, 2)

            # 在疊加畫面上補上模式與馬達狀態
            cv2.putText(
                overlay,
                f"Mode:{mode} | Steer:{steering:+.1f} | L:{left_pwm:.0f} R:{right_pwm:.0f} | FPS:{fps_ema:.1f}",
                (12, 462),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            # 更新共享狀態給 Web UI
            with state_lock:
                state["fps"] = round(fps_ema, 1)
                state["error"] = det["error"] if det["error"] is not None else 0.0
                state["steering"] = steering
                state["lane_mode"] = det["lane_mode"]
                state["confidence"] = det["confidence"]
                state["left_pwm"] = left_pwm
                state["right_pwm"] = right_pwm
                state["event"] = event

            # 寫入黑盒 LOG / CSV / MP4
            if blackbox.recording:
                row = {
                    "frame_id": frame_id,
                    "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                    "brightness": det["brightness"],
                    "white_ratio": det["white_ratio"],
                    "roi_white_pixels": det["roi_white_pixels"],
                    "left_x": det["left_x"],
                    "right_x": det["right_x"],
                    "lane_width": det["lane_width"],
                    "lane_mode": det["lane_mode"],
                    "confidence": det["confidence"],
                    "error": det["error"] if det["error"] is not None else "",
                    "dt": dt_pid,
                    "p_term": p_term,
                    "i_term": i_term,
                    "d_term": d_term,
                    "steering": steering,
                    "left_pwm": left_pwm,
                    "right_pwm": right_pwm,
                    "fps": round(fps_ema, 1),
                    "process_ms": process_ms,
                    "i2c_ms": i2c_ms,
                    "mode": mode,
                    "event": event,
                }
                blackbox.record(row, overlay)
                if event:
                    blackbox.log_event(f"F={frame_id} {event} err={det['error']} steer={steering}")

            # 壓縮串流畫面
            ok1, buf1 = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 65])
            ok2, buf2 = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with frame_lock:
                if ok1:
                    raw_frame_bytes = buf1.tobytes()
                if ok2:
                    lane_frame_bytes = buf2.tobytes()

        except Exception as e:
            print(f"[Main Loop Error] {e}")
            motor.stop()
            time.sleep(0.1)


threading.Thread(target=vision_and_control_worker, daemon=True).start()


def make_mjpeg_stream(kind):
    while True:
        with frame_lock:
            frame_bytes = raw_frame_bytes if kind == "raw" else lane_frame_bytes
        if frame_bytes:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.03)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/stream_raw")
def stream_raw():
    return Response(make_mjpeg_stream("raw"), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stream_lane")
def stream_lane():
    return Response(make_mjpeg_stream("lane"), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    with state_lock:
        data = dict(state)
    data.update({
        "kp": pid.kp,
        "ki": pid.ki,
        "kd": pid.kd,
        "max_output": pid.max_output,
        "max_step": pid.max_step,
        "exposure_value": CAMERA_CONTROLS.get("ExposureValue"),
        "min_inner_pwm_ratio": motor.MIN_INNER_PWM_RATIO,
        "white_thresh": detector.white_thresh,
        "max_sat": detector.max_sat,
        "roi_top": detector.roi_top,
        "lane_width": round(detector.estimated_lane_width, 1),
    })
    return jsonify(data)


@app.route("/api/mode", methods=["POST"])
def api_mode():
    req = request.get_json(force=True)
    new_mode = req.get("mode", "MANUAL").upper()
    if new_mode not in ("MANUAL", "AUTO"):
        return jsonify({"ok": False}), 400

    with state_lock:
        state["mode"] = new_mode
        if new_mode == "AUTO":
            state["reset_tracking"] = True

    pid.reset()
    if new_mode == "MANUAL":
        motor.stop()
    blackbox.log_event(f"MODE_SWITCH_TO_{new_mode}")
    return jsonify({"ok": True, "mode": new_mode})


@app.route("/api/params", methods=["POST"])
def api_params():
    req = request.get_json(force=True)
    pid.update_params(
        kp=req.get("kp"),
        ki=req.get("ki"),
        kd=req.get("kd"),
        max_output=req.get("max_output"),
    )
    detector.update_params(
        white_thresh=req.get("white_thresh"),
        max_sat=req.get("max_sat"),
        roi_top=req.get("roi_top"),
        lane_width=req.get("lane_width"),
    )
    with state_lock:
        if "base_speed" in req:
            state["base_speed"] = int(req["base_speed"])
        if "manual_speed" in req:
            state["manual_speed"] = int(req["manual_speed"])

    blackbox.log_event(
        f"PARAMS_UPDATED kp={pid.kp} ki={pid.ki} kd={pid.kd} max_out={pid.max_output} "
        f"spd={state['base_speed']} thr={detector.white_thresh} roi={detector.roi_top}"
    )
    return jsonify({"ok": True})


@app.route("/api/manual", methods=["POST"])
def api_manual():
    req = request.get_json(force=True)
    action = req.get("action", "stop")
    with state_lock:
        if state["mode"] != "MANUAL" and action != "stop":
            return jsonify({"ok": False, "msg": "請先切換為手動模式"})
        speed = int(req.get("speed", state["manual_speed"]))

    if action == "stop":
        with state_lock:
            state["mode"] = "MANUAL"
        motor.stop()
    else:
        motor.manual_action(action, speed)
    return jsonify({"ok": True})


@app.route("/api/record", methods=["POST"])
def api_record():
    req = request.get_json(force=True)
    action = req.get("action", "toggle")
    if action == "start" or (action == "toggle" and not blackbox.recording):
        run_dir = blackbox.start()
        with state_lock:
            state["recording"] = True
            state["run_dir"] = run_dir
    else:
        run_dir = blackbox.stop()
        with state_lock:
            state["recording"] = False
            state["run_dir"] = run_dir or state["run_dir"]
    return jsonify({"ok": True, "recording": blackbox.recording, "run_dir": state["run_dir"]})


if __name__ == "__main__":
    try:
        print("AI 自走車 HW3 啟動！請開啟 http://<你的樹莓派IP>:5000")
        app.run(host="0.0.0.0", port=5000, threaded=True)
    finally:
        blackbox.stop()
        motor.stop()
        picam2.stop()
        picam2.close()