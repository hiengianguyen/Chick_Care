# module_2.py

import numpy as np
import math


class BehaviorAnalyzer:
    def __init__(self):
        # Lưu lịch sử vị trí để phát hiện đứng yên
        self.history = {}
        self.max_history = 20   # số frame lưu lại

    # ===============================
    # 1️⃣ Lọc box cụm bằng median
    # ===============================
    def filter_valid_chickens(self, predictions):

        if len(predictions) == 0:
            return []

        # Tính diện tích tất cả box
        areas = [p["width"] * p["height"] for p in predictions]

        median_area = np.median(areas)

        # Ngưỡng: gấp đôi median
        area_threshold = median_area * 2

        valid = []

        for p in predictions:
            area = p["width"] * p["height"]

            if area <= area_threshold:
                valid.append(p)

        return valid


    # ===============================
    # 2️⃣ Tính trung tâm đàn
    # ===============================
    def compute_center(self, chickens):

        if len(chickens) == 0:
            return None, None

        mean_x = sum(p["x"] for p in chickens) / len(chickens)
        mean_y = sum(p["y"] for p in chickens) / len(chickens)

        return mean_x, mean_y


    # ===============================
    # 3️⃣ Phát hiện tách đàn
    # ===============================
    def detect_separation(self, chickens, mean_x, mean_y):

        alerts = []

        if mean_x is None:
            return alerts

        distances = []

        # Tính khoảng cách của từng con tới trung tâm
        for p in chickens:
            dx = p["x"] - mean_x
            dy = p["y"] - mean_y
            distance = math.sqrt(dx * dx + dy * dy) # tránh số âm cộng với nhau

            distances.append(distance)

        # Ngưỡng động theo đàn
        mean_distance = sum(distances) / len(distances)
        threshold = mean_distance * 2

        # Kiểm tra con nào vượt ngưỡng
        for i, p in enumerate(chickens):
            if distances[i] > threshold:
                alerts.append({
                    "type": "separation",
                    "x": p["x"],
                    "y": p["y"]
                })
        return alerts

    # ===============================
    # 4️⃣ Phát hiện đứng yên
    # ===============================
    def detect_stationary(self, chickens):

        alerts = []

        for i, p in enumerate(chickens):

            key = i   # nếu chưa có tracking ID, dùng index tạm

            if key not in self.history:
                self.history[key] = []

            self.history[key].append((p["x"], p["y"]))

            # Giữ lại tối đa max_history frame
            if len(self.history[key]) > self.max_history:
                self.history[key].pop(0)

            # Nếu đủ dữ liệu
            if len(self.history[key]) == self.max_history:

                old_x, old_y = self.history[key][0]
                new_x, new_y = self.history[key][-1]

                movement = math.sqrt(
                    (new_x - old_x) ** 2 +
                    (new_y - old_y) ** 2
                )

                if movement < 5:  # ngưỡng pixel
                    alerts.append({
                        "type": "stationary",
                        "x": p["x"],
                        "y": p["y"]
                    })

        return alerts


    # ===============================
    # 5️⃣ Hàm chính gọi tất cả
    # ===============================
    def analyze(self, predictions):

        results = []

        # Bước 1: lọc box cụm
        valid_chickens = self.filter_valid_chickens(predictions)

        if len(valid_chickens) == 0:
            return results

        # Bước 2: tính trung tâm
        mean_x, mean_y = self.compute_center(valid_chickens)

        # Bước 3: phát hiện tách đàn
        separation_alerts = self.detect_separation(
            valid_chickens, mean_x, mean_y
        )

        # Bước 4: phát hiện đứng yên
        stationary_alerts = self.detect_stationary(
            valid_chickens
        )

        results.extend(separation_alerts)
        results.extend(stationary_alerts)

        return results