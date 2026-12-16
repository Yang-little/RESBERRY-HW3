# pid_controller.py
import time


class PIDController:
    def __init__(self, kp=0.25, ki=0.0, kd=0.08, max_output=28.0, d_alpha=0.25, max_step=8.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_output = max_output
        self.d_alpha = d_alpha  # D 項低通濾波係數
        self.max_step = max_step  # 單幀轉向變化上限，避免反光時左右狂甩

        self.prev_error = 0.0
        self.prev_time = None
        self.integral = 0.0
        self.d_filtered = 0.0
        self.prev_output = 0.0

    def reset(self):
        self.prev_error = 0.0
        self.prev_time = None
        self.integral = 0.0
        self.d_filtered = 0.0
        self.prev_output = 0.0

    def update_params(self, kp=None, ki=None, kd=None, max_output=None, max_step=None):
        if kp is not None:
            self.kp = float(kp)
        if ki is not None:
            self.ki = float(ki)
        if kd is not None:
            self.kd = float(kd)
        if max_output is not None:
            # 轉向輸出上限：太大會讓內側輪掉到 0 而甩尾
            self.max_output = max(1.0, min(100.0, float(max_output)))
        if max_step is not None:
            self.max_step = max(1.0, min(50.0, float(max_step)))

    def compute(self, error, is_single_u_turn=False):
        """
        輸入: error (px) = 車道中心 X - 畫面中心 X
        輸出: (steering, dt, p_term, i_term, d_term)
        """
        now = time.time()
        if self.prev_time is None:
            dt = 0.033
            derivative = 0.0
        else:
            dt = max(now - self.prev_time, 0.01)
            derivative = (error - self.prev_error) / dt

        # 微分項低通濾波，避免影像跳動造成馬達劇烈抽動
        self.d_filtered = (
            self.d_alpha * derivative + (1.0 - self.d_alpha) * self.d_filtered
        )

        # 積分項與防飽和 (Anti-windup)
        self.integral += error * dt
        self.integral = max(-300.0, min(300.0, self.integral))

        p_term = self.kp * error
        i_term = self.ki * self.integral
        d_term = self.kd * self.d_filtered

        raw_steering = p_term + i_term + d_term
        steering = max(-self.max_output, min(self.max_output, raw_steering))

        # 限速：即使 error 因反光瞬間跳動，轉向也只能漸進變化
        steering = max(
            self.prev_output - self.max_step,
            min(self.prev_output + self.max_step, steering),
        )
        self.prev_output = steering

        self.prev_error = error
        self.prev_time = now

        return (
            round(steering, 2),
            round(dt, 4),
            round(p_term, 2),
            round(i_term, 2),
            round(d_term, 2),
        )