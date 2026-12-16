# motor_control.py
import threading
import time
from LOBOROBOT2 import LOBOROBOT


class MotorController:
    # 內側輪至少保留基礎速度的 35%，避免差速過大讓麥克納姆輪失去橫向抓地力
    MIN_INNER_PWM_RATIO = 0.35

    def __init__(self):
        self.robot = LOBOROBOT()
        self.lock = threading.Lock()
        self.last_left_pwm = 0.0
        self.last_right_pwm = 0.0
        self.last_i2c_ms = 0.0
        self.last_i2c_error = 0

    @staticmethod
    def _clamp(val, low=0.0, high=100.0):
        return max(low, min(high, float(val)))

    def steer(self, base_speed, steering):
        """
        左右輪差速轉向 (自動駕駛用)
        steering > 0 -> 右轉 (左輪加速、右輪減速)
        steering < 0 -> 左轉 (左輪減速、右輪加速)
        回傳: (left_pwm, right_pwm, i2c_ms, i2c_error)
        """
        base_speed = self._clamp(base_speed, 0, 100)
        # 即使 PID 上限調大，也不讓任側輪被差速壓到 0 (例如 base=26 時最多 ±16.9)
        max_diff = base_speed * (1.0 - self.MIN_INNER_PWM_RATIO)
        steering = max(-max_diff, min(max_diff, float(steering)))

        left_pwm = self._clamp(base_speed + steering, 0, 100)
        right_pwm = self._clamp(base_speed - steering, 0, 100)

        t0 = time.perf_counter()
        err = 0
        with self.lock:
            try:
                # 左側: 馬達 0 (左前), 馬達 2 (左後)
                self.robot.MotorRun(0, "forward", left_pwm)
                self.robot.MotorRun(2, "forward", left_pwm)
                # 右側: 馬達 1 (右前), 馬達 3 (右後)
                self.robot.MotorRun(1, "forward", right_pwm)
                self.robot.MotorRun(3, "forward", right_pwm)
            except Exception as e:
                err = 1
                print(f"[I2C Steer Error] {e}")

        i2c_ms = (time.perf_counter() - t0) * 1000.0
        self.last_left_pwm = round(left_pwm, 1)
        self.last_right_pwm = round(right_pwm, 1)
        self.last_i2c_ms = round(i2c_ms, 2)
        self.last_i2c_error = err
        return self.last_left_pwm, self.last_right_pwm, self.last_i2c_ms, err

    def manual_action(self, action, speed):
        """手動遙控指令 (含後退緩啟動，減少 RPi 5 瞬間壓降)"""
        speed = self._clamp(speed, 0, 100)
        t0 = time.perf_counter()
        err = 0
        with self.lock:
            try:
                if action == "forward":
                    self.robot.moveforward(speed, 0)
                    self.last_left_pwm, self.last_right_pwm = speed, speed
                elif action == "backward":
                    # 先以一半速度緩啟動 30ms，避免大電流拉垮樹莓派電源
                    self.robot.movebackward(speed * 0.5, 0)
                    time.sleep(0.03)
                    self.robot.movebackward(speed, 0)
                    self.last_left_pwm, self.last_right_pwm = -speed, -speed
                elif action == "left":
                    self.robot.turnLeft(speed, 0)
                    self.last_left_pwm, self.last_right_pwm = -speed, speed
                elif action == "right":
                    self.robot.turnRight(speed, 0)
                    self.last_left_pwm, self.last_right_pwm = speed, -speed
                else:
                    self.robot.t_stop(0)
                    self.last_left_pwm, self.last_right_pwm = 0.0, 0.0
            except Exception as e:
                err = 1
                print(f"[I2C Manual Error] {e}")

        self.last_i2c_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_i2c_error = err
        return self.last_left_pwm, self.last_right_pwm, self.last_i2c_ms, err

    def stop(self):
        """緊急停車"""
        with self.lock:
            try:
                self.robot.t_stop(0)
            except Exception:
                for m in range(4):
                    try:
                        self.robot.MotorStop(m)
                    except Exception:
                        pass
            self.last_left_pwm = 0.0
            self.last_right_pwm = 0.0