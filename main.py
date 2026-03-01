import cv2
from inference_sdk import InferenceHTTPClient
from module_1 import FlockMonitor
from module_2 import BehaviorAnalyzer

# ====== KẾT NỐI ROBOFLOW ======
CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="9Jn7ADj8ghfbbPwGxKS2"   # <-- thay bằng key của bạn
)

MODEL_ID = "chicken-zqstb/2"  # ví dụ: chicken-detect/1

# ====== MỞ WEBCAM ======
cap = cv2.VideoCapture(0)  # 0 = webcam mặc định
monitor = FlockMonitor()

if not cap.isOpened():
    print("❌ Không mở được webcam")
    exit()

print("✅ Webcam đã mở")
frame_count = 0
predictions = []
check_show_value = False
analyzer = BehaviorAnalyzer()
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ====== VẼ KẾT QUẢ ======
    frame = cv2.resize(frame, (640, 480))

    frame_count += 1
    if frame_count % 5 == 0:
        check_show_value = True
        result = CLIENT.infer(frame, model_id=MODEL_ID)
        predictions = result.get("predictions", [])
    else:
        check_show_value = False

    if check_show_value:
        stable_count, missing_alert, crowding_alert = monitor.process(
            predictions,
            frame.shape[1],
            frame.shape[0]
        )

        print(f"Số gà ổn định: {stable_count}")
        print(f"Số gà thiếu sót: {missing_alert}")
        print(f"Mật độ gà: {crowding_alert}")
        print("---------end----------")

    for pred in predictions:
        x = int(pred["x"] - pred["width"] / 2)
        y = int(pred["y"] - pred["height"] / 2)
        w = int(pred["width"])
        h = int(pred["height"])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        alerts = analyzer.analyze(predictions)
        # for alert in alerts:
        #     if alert["type"] == "separation":
        #         print("⚠ Gà tách đàn")
        #
        #     if alert["type"] == "stationary":
        #         print("⚠ Gà đứng yên bất thường")


    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
