import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

VIDEO_SOURCE = 0
OUTPUT_PATH = "result.mp4"
POSE_MODEL_PATH = "yolo11n-pose.pt"
FACE_MODEL_PATH = "face_landmarker.task"
FONT_PATH = "C:/Windows/Fonts/arial.ttf"

PERSON_CONF = 0.5
POINT_CONF = 0.5
UPRIGHT_LEVEL = 0.45
LYING_LEVEL = 0.15
EAR_THRESHOLD = 0.20
SLEEP_TIME = 2.0

NOSE = 0
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

LEFT_EYE_IDS = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDS = [362, 385, 387, 263, 373, 380]

# Названия поз и состояний — в одном месте, чтобы не было опечаток
P_NONE = "Нет человека"
P_NO_SHOULDERS = "Не видно плеч"
P_UPRIGHT = "Сидит прямо"
P_LEAN = "Наклонился"
P_LYING = "Лежит на парте"

S_ATTENTIVE = "Внимателен"
S_LEAN = "Наклонился"
S_LYING = "Лежит на парте"
S_SLEEP = "Спит"
S_ABSENT = "Нет на месте"
S_UNKNOWN = "Не определено"

STATE_COLORS = {
    S_ATTENTIVE: (0, 220, 0),
    S_LEAN: (255, 220, 0),
    S_LYING: (255, 140, 0),
    S_SLEEP: (255, 0, 0),
    S_ABSENT: (180, 180, 180),
    S_UNKNOWN: (180, 180, 180),
}


def draw_lines(frame, lines):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(FONT_PATH, 26)
    except OSError:
        font = ImageFont.load_default()
    y = 10
    for text, color in lines:
        right = 15 + 14 * len(text)
        draw.rectangle((5, y - 2, right, y + 30), fill=(0, 0, 0))
        draw.text((10, y), text, font=font, fill=color)
        y += 36
    frame[:] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


pose_model = YOLO(POSE_MODEL_PATH)
base_options = mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
)
face_detector = vision.FaceLandmarker.create_from_options(options)


def get_main_person(result):
    if result.keypoints is None or len(result.boxes) == 0:
        return None, None
    boxes = result.boxes.xyxy.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    i = int(np.argmax(areas))
    points = result.keypoints.xy[i].cpu().numpy()
    conf = result.keypoints.conf[i].cpu().numpy()
    return points, conf


def get_posture(points, conf):
    if points is None:
        return P_NONE, None
    if conf[LEFT_SHOULDER] < POINT_CONF or conf[RIGHT_SHOULDER] < POINT_CONF:
        return P_NO_SHOULDERS, None
    shoulder_y = (points[LEFT_SHOULDER][1] + points[RIGHT_SHOULDER][1]) / 2
    shoulder_width = abs(points[LEFT_SHOULDER][0] - points[RIGHT_SHOULDER][0])
    if shoulder_width < 1:
        return P_NO_SHOULDERS, None
    head_level = (shoulder_y - points[NOSE][1]) / shoulder_width
    if head_level > UPRIGHT_LEVEL:
        return P_UPRIGHT, head_level
    elif head_level > LYING_LEVEL:
        return P_LEAN, head_level
    else:
        return P_LYING, head_level


def eye_aspect_ratio(landmarks, ids, w, h):
    p = [np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in ids]
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horizontal = np.linalg.norm(p[0] - p[3])
    return vertical / (2 * horizontal)


def get_eyes(frame, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = face_detector.detect_for_video(mp_image, timestamp_ms)
    if not result.face_landmarks:
        return None, []
    landmarks = result.face_landmarks[0]
    h, w = frame.shape[:2]
    left = eye_aspect_ratio(landmarks, LEFT_EYE_IDS, w, h)
    right = eye_aspect_ratio(landmarks, RIGHT_EYE_IDS, w, h)
    eye_points = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
                  for i in LEFT_EYE_IDS + RIGHT_EYE_IDS]
    return (left + right) / 2, eye_points


cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print("Не удалось открыть источник видео:", VIDEO_SOURCE)
    exit()

IS_CAMERA = isinstance(VIDEO_SOURCE, int)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0 or fps > 120:
    fps = 25

out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"),
                      fps, (width, height))

stats = {}
eyes_closed_since = None
frame_counter = 0
start_time = time.monotonic()
prev_time = 0.0
last_ts = -1

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_counter += 1

    if IS_CAMERA:
        frame = cv2.flip(frame, 1)
        now = time.monotonic() - start_time
    else:
        now = frame_counter / fps

    dt = now - prev_time
    prev_time = now

    timestamp_ms = int(now * 1000)
    if timestamp_ms <= last_ts:
        timestamp_ms = last_ts + 1
    last_ts = timestamp_ms

    result = pose_model(frame, conf=PERSON_CONF, verbose=False)[0]
    points, conf = get_main_person(result)
    posture, head_level = get_posture(points, conf)

    ear, eye_points = get_eyes(frame, timestamp_ms)
    if ear is None:
        eyes = "Лицо не найдено"
        eyes_closed_since = None
    elif ear < EAR_THRESHOLD:
        eyes = "Закрыты"
        if eyes_closed_since is None:
            eyes_closed_since = now
    else:
        eyes = "Открыты"
        eyes_closed_since = None

    if posture == P_NONE:
        state = S_ABSENT
    elif eyes_closed_since is not None and now - eyes_closed_since >= SLEEP_TIME:
        state = S_SLEEP
    elif posture == P_LYING:
        state = S_LYING
    elif posture == P_LEAN:
        state = S_LEAN
    elif posture == P_UPRIGHT:
        state = S_ATTENTIVE
    else:
        state = S_UNKNOWN

    stats[state] = stats.get(state, 0) + dt

    annotated = result.plot(boxes=False)
    for x, y in eye_points:
        cv2.circle(annotated, (x, y), 2, (0, 255, 255), -1)

    level_text = f"{head_level:.2f}" if head_level is not None else "-"
    ear_text = f"{ear:.2f}" if ear is not None else "-"
    lines = [
        (f"Поза: {posture} (уровень головы {level_text})", (255, 255, 255)),
        (f"Глаза: {eyes} (EAR {ear_text})", (255, 255, 255)),
        (f"Состояние: {state}", STATE_COLORS.get(state, (255, 255, 255))),
    ]
    draw_lines(annotated, lines)

    out.write(annotated)
    cv2.imshow("Attention monitor", annotated)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

# Всё ниже — ПОСЛЕ цикла
cap.release()
out.release()
cv2.destroyAllWindows()

total = sum(stats.values())
print("---------------")
print("Статистика по состояниям")
print("---------------")
for state, seconds in sorted(stats.items(), key=lambda item: -item[1]):
    percent = 100 * seconds / total if total > 0 else 0
    print(f"{state:15s} {seconds:7.1f} сек. {percent:5.1f} %")
print("Обработано кадров:", frame_counter)
print("Результат сохранён в:", OUTPUT_PATH)
