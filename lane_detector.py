# lane_detector.py
import cv2
import numpy as np


class LaneDetector:
    def __init__(
        self,
        white_thresh=140,
        max_sat=65,
        roi_top=0.62,
        estimated_lane_width=320,
        center_offset=0.0,
    ):
        self.white_thresh = int(white_thresh)
        self.max_sat = int(max_sat)
        self.roi_top = float(roi_top)
        self.estimated_lane_width = float(estimated_lane_width)
        self.center_offset = float(center_offset)
        # 自適應二值化：解決「暗處抓不到 / 亮處吃反光」的兩難
        self.use_adaptive = True
        self.adapt_block = 51      # 必須是奇數；越大越看大範圍對比
        self.adapt_c = -12         # 越負越嚴格（越少雜訊）
        self.min_brightness = 95   # 絕對亮度下限，避免暗處雜訊被 adaptive 誤判
        # 寬度/形狀過濾：忽略大片反光，只保留細長白線
        self.max_blob_width = 150  # 輪廓外接矩形最大寬度(px)，超過視為大片反光
        self.max_blob_aspect = 1.8 # 寬/高上限，寬扁塊通常是反光而非車道線

        self.prev_left_x = None
        self.prev_right_x = None

    def update_params(self, white_thresh=None, roi_top=None, lane_width=None, max_sat=None, center_offset=None):
        if white_thresh is not None:
            self.white_thresh = int(white_thresh)
            # 讓 UI 的「白色亮度閾值」同時作為 adaptive 的絕對亮度下限
            self.min_brightness = max(40, min(220, int(white_thresh) - 35))
        if roi_top is not None:
            self.roi_top = max(0.30, min(0.85, float(roi_top)))
        if lane_width is not None:
            self.estimated_lane_width = max(120.0, min(600.0, float(lane_width)))
        if max_sat is not None:
            self.max_sat = int(max_sat)
        if center_offset is not None:
            self.center_offset = float(center_offset)

    def _build_six_point_roi(self, h, w):
        top_y = int(h * self.roi_top)
        mid_y = int(h * (self.roi_top + (1.0 - self.roi_top) * 0.45))
        pts = np.array(
            [
                [int(0.03 * w), int(0.98 * h)],
                [int(0.08 * w), mid_y],
                [int(0.22 * w), top_y],
                [int(0.78 * w), top_y],
                [int(0.92 * w), mid_y],
                [int(0.97 * w), int(0.98 * h)],
            ],
            dtype=np.int32,
        )
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        return mask, pts

    def _find_side_centroid(self, binary_side, x_offset, min_area=120, max_area=18000):
        """找出單側有效白線的質心 X（過濾雜訊、大片反光、寬扁反光塊）"""
        contours, _ = cv2.findContours(
            binary_side, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        valid_pts_x = []
        total_area = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            # 寬度過濾：白膠帶是細長條；大片反光通常很寬或寬扁
            if bw > self.max_blob_width:
                continue
            aspect = bw / max(float(bh), 1.0)
            if aspect > self.max_blob_aspect and bh < 120:
                # 寬扁且不夠高的塊視為反光；細長直條允許較高
                continue

            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = (M["m10"] / M["m00"]) + x_offset
                valid_pts_x.append((cx, area))
                total_area += area

        if not valid_pts_x:
            return None, 0

        # 面積加權平均質心
        weighted_x = sum(cx * a for cx, a in valid_pts_x) / total_area
        return round(weighted_x, 1), int(total_area)

    def detect(self, frame_bgr, frame_id=0):
        h, w = frame_bgr.shape[:2]
        center_x = w / 2.0

        # 1. 灰階 + 高斯模糊 + 亮度統計
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        brightness = float(np.mean(gray[int(h * self.roi_top):, :]))

        # 2. 白色二值化 + HSV 低飽和度過濾 (抗木地板暖色反光)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask_low_sat = cv2.inRange(hsv[:, :, 1], 0, self.max_sat)

        if self.use_adaptive:
            # 自適應二值化：依局部對比判斷白線，暗處也能抓到
            block = self.adapt_block if self.adapt_block % 2 == 1 else self.adapt_block + 1
            block = max(3, block)
            mask_adapt = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, block, self.adapt_c,
            )
            # 絕對亮度下限：避免很暗的地板紋理被 adaptive 誤選
            _, mask_floor = cv2.threshold(
                blurred, max(40, self.min_brightness), 255, cv2.THRESH_BINARY
            )
            white_mask = cv2.bitwise_and(mask_adapt, mask_low_sat)
            white_mask = cv2.bitwise_and(white_mask, mask_floor)
        else:
            _, mask_bright = cv2.threshold(
                blurred, self.white_thresh, 255, cv2.THRESH_BINARY
            )
            white_mask = cv2.bitwise_and(mask_bright, mask_low_sat)

        # 形態學去雜訊與補洞
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

        # 3. 套用六點 ROI 遮罩
        roi_mask, roi_pts = self._build_six_point_roi(h, w)
        roi_white = cv2.bitwise_and(white_mask, roi_mask)

        roi_area = max(int(cv2.countNonZero(roi_mask)), 1)
        roi_white_pixels = int(cv2.countNonZero(roi_white))
        white_ratio = round(roi_white_pixels / roi_area, 4)

        # 4. 分左右半區找白線質心 (加上寬度/形狀過濾，忽略大片反光)
        mid_x = w // 2
        left_x, _ = self._find_side_centroid(
            roi_white[:, :mid_x], 0, min_area=120, max_area=12000
        )
        right_x, _ = self._find_side_centroid(
            roi_white[:, mid_x:], mid_x, min_area=120, max_area=12000
        )

        # 5. 反光 / 異常寬度與跳動檢查
        event = ""
        lane_mode = "NONE"
        lane_width = 0.0
        confidence = 0.0
        error = None

        # 雙線都在
        if left_x is not None and right_x is not None:
            lane_width = round(right_x - left_x, 1)
            if 120.0 <= lane_width <= 580.0:
                lane_mode = "BOTH"
                lane_center = (left_x + right_x) / 2.0
                error = round(lane_center - center_x - self.center_offset, 1)
                # 平滑更新車道寬度估計
                self.estimated_lane_width = (
                    0.9 * self.estimated_lane_width + 0.1 * lane_width
                )
                confidence = 0.95
            else:
                # 寬度異常（常見於反光或急彎單線跨過中線）
                event = "ABNORMAL_LANE_WIDTH"
                confidence = 0.25

        # 只有左線 (急右彎)
        elif left_x is not None:
            lane_mode = "LEFT_ONLY"
            lane_center = left_x + (self.estimated_lane_width / 2.0)
            error = round(lane_center - center_x - self.center_offset, 1)
            confidence = 0.65

        # 只有右線 (急左彎)
        elif right_x is not None:
            lane_mode = "RIGHT_ONLY"
            lane_center = right_x - (self.estimated_lane_width / 2.0)
            error = round(lane_center - center_x - self.center_offset, 1)
            confidence = 0.65

        else:
            lane_mode = "NONE"
            event = "LANE_LOST"
            confidence = 0.0

        # 單幀質心跳動過大扣可信度，但仍平滑跟進避免永久鎖死在 0.35
        if left_x is not None and self.prev_left_x is not None:
            if abs(left_x - self.prev_left_x) > 120:
                confidence = min(confidence, 0.35)
                event = event or "LEFT_JUMP_GLARE"
        if right_x is not None and self.prev_right_x is not None:
            if abs(right_x - self.prev_right_x) > 120:
                confidence = min(confidence, 0.35)
                event = event or "RIGHT_JUMP_GLARE"

        # 整片 ROI 爆白代表反光干擾，防止車子跟著假白線盲開：
        # 壓低信心讓上層進入 LANE_MEMORY / LOW_CONF_SLOW，而不是照著假 error 轉向
        if white_ratio > 0.35:
            event = "GLARE_HIGH_WHITE_RATIO"
            confidence = min(confidence, 0.30)

        norm_err = round(float(error) / max(1.0, w / 2.0), 4) if error is not None else 0.0

        # 更新追蹤基準（低信心時平滑更新，丟線時重置）
        if left_x is not None:
            if self.prev_left_x is None or confidence >= 0.5:
                self.prev_left_x = left_x
            else:
                self.prev_left_x = round(0.7 * self.prev_left_x + 0.3 * left_x, 1)
        else:
            self.prev_left_x = None

        if right_x is not None:
            if self.prev_right_x is None or confidence >= 0.5:
                self.prev_right_x = right_x
            else:
                self.prev_right_x = round(0.7 * self.prev_right_x + 0.3 * right_x, 1)
        else:
            self.prev_right_x = None

        # 6. 繪製疊加除錯圖 (ROI 框、質心、偏差箭頭、frame_id)
        overlay = frame_bgr.copy()
        overlay[roi_white > 0] = (0, 220, 80)
        cv2.polylines(overlay, [roi_pts], True, (255, 200, 0), 2)

        y_draw = int(h * (self.roi_top + 1.0) / 2.0)
        cv2.line(
            overlay,
            (int(center_x), int(h * self.roi_top)),
            (int(center_x), h),
            (255, 255, 255),
            2,
        )

        if left_x is not None:
            cv2.circle(overlay, (int(left_x), y_draw), 8, (255, 100, 0), -1)
        if right_x is not None:
            cv2.circle(overlay, (int(right_x), y_draw), 8, (255, 100, 0), -1)

        if error is not None:
            target_x = int(max(0, min(w - 1, center_x + error)))
            cv2.circle(overlay, (target_x, y_draw), 8, (0, 0, 255), -1)
            cv2.arrowedLine(
                overlay,
                (int(center_x), y_draw),
                (target_x, y_draw),
                (0, 255, 255),
                3,
                tipLength=0.25,
            )

        cv2.putText(
            overlay,
            f"F:{frame_id} | Mode:{lane_mode} | Conf:{confidence:.2f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 255),
            2,
        )
        err_str = f"{error:+.1f}px" if error is not None else "LOST"
        cv2.putText(
            overlay,
            f"Error:{err_str} | White:{white_ratio*100:.1f}% | Bri:{brightness:.0f}",
            (12, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 0) if confidence >= 0.5 else (0, 80, 255),
            2,
        )

        return {
            "overlay": overlay,
            "left_x": left_x if left_x is not None else "",
            "right_x": right_x if right_x is not None else "",
            "lane_width": lane_width,
            "lane_mode": lane_mode,
            "confidence": round(confidence, 2),
            "error": error,
            "norm_err": norm_err,
            "brightness": round(brightness, 1),
            "white_ratio": white_ratio,
            "roi_white_pixels": roi_white_pixels,
            "event": event,
        }