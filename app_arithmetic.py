import hashlib
import re
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parent
OPERATORS = "+-*/"
DISPLAY = str.maketrans("-*/", "−×÷")
EXPRESSION = re.compile(r"[0-9]+(?:[+*/-][0-9]+)+")


@st.cache_resource
def load_models(directory):
    models = []
    for filename, classes in (("digit_cnn_final.pt", 10), ("operator_cnn_15.pt", 4)):
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, classes),
        )
        model.load_state_dict(
            torch.load(directory / filename, map_location="cpu", weights_only=True)
        )
        models.append(model.eval())
    return models


def segment(gray):
    # 종이의 밝기를 추정하고 주변보다 어두운 펜 획을 강조
    sigma = max(3, min(gray.shape) * 0.035)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    contrast = cv2.subtract(background, gray)
    threshold, _ = cv2.threshold(
        contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, ink = cv2.threshold(
        contrast, max(18, threshold), 255, cv2.THRESH_BINARY
    )
    occupied = np.any(ink > 0, axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
    boxes, masks = [], []
    for x1, x2 in zip(edges[::2], edges[1::2]):
        band = ink[:, x1:x2]
        points = cv2.findNonZero(band)
        x, y, w, h = cv2.boundingRect(points)
        if len(points) < max(5, gray.size * 0.00001):
            continue
        boxes.append((int(x1 + x), y, int(x1 + x + w), y + h))
        masks.append(band[y:y + h, x:x + w])
    return boxes, masks


def normalize(mask):
    h, w = mask.shape
    scale = 20 / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x, y = (28 - nw) // 2, (28 - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def recognize(masks, boxes, digit_model, operator_model):
    tensors = torch.from_numpy(np.stack([normalize(m) for m in masks])).float()[:, None] / 255
    with torch.inference_mode():
        digits = digit_model(tensors).log_softmax(dim=1).numpy()
        operators = operator_model(tensors).log_softmax(dim=1).numpy()

    for i, (digit_scores, operator_scores) in enumerate(zip(digits, operators), start=1):
        digit = int(digit_scores.argmax())
        operator = OPERATORS[int(operator_scores.argmax())].translate(DISPLAY)
        print(f"{i}번째 조각 | 숫자 모델: {digit} | 기호 모델: {operator}")
    # Compare plausible paths. A binary operator needs a number on both sides.
    states = {(False, False): (0.0, "")}
    for index, mask in enumerate(masks):
        d = int(digits[index].argmax())
        h, w = mask.shape
        scores = operators[index].copy()
        # The operator model only knows operators, so its confidence is not
        # sufficient evidence that a shape is an operator.
        bias = -0.30
        if w >= 2.7 * h:
            scores[1] += 2.0
        if 0.55 <= w / h <= 1.8:
            middle_rows = mask[h // 4:max(h // 4 + 1, 3 * h // 4), :]
            middle_cols = mask[:, w // 3:max(w // 3 + 1, 2 * w // 3)]
            horizontal = (middle_rows > 0).sum(axis=1).max() / w
            vertical = (middle_cols > 0).sum(axis=0).max() / h
            if horizontal >= 0.55 and vertical >= 0.55:
                scores[0] += 1.6
        if w < 0.30 * h:
            bias -= 2.0

        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count >= 4:
            bar = 1 + int(stats[1:, cv2.CC_STAT_WIDTH].argmax())
            bx, by = centers[bar]
            dots = [cy - by for i, (cx, cy) in enumerate(centers[1:], 1)
                    if i != bar and abs(cx - bx) < w * 0.4
                    and stats[i, cv2.CC_STAT_WIDTH] < w * 0.55]
            if any(dy < -h * 0.15 for dy in dots) and any(dy > h * 0.15 for dy in dots):
                scores[3] += 2.0

        # 주변 숫자와 떨어진 교차 획에만 곱셈 점수를 더한다.
        spaced = False
        if 0 < index < len(boxes) - 1:
            left_gap = boxes[index][0] - boxes[index - 1][2]
            right_gap = boxes[index + 1][0] - boxes[index][2]
            spaced = min(left_gap, right_gap) >= 0.12 * h

        if spaced and 0.4 <= w / h <= 1.8:
            square = cv2.resize(mask, (24, 24), interpolation=cv2.INTER_AREA)
            ink = (square > 64).astype(np.uint8)
            near_ink = cv2.dilate(ink, np.ones((5, 5), dtype=np.uint8))
            points = np.array([3, 7, 12, 16, 20])
            diagonal_a = np.count_nonzero(near_ink[points, points])
            diagonal_b = np.count_nonzero(near_ink[points, 23 - points])
            if diagonal_a >= 4 and diagonal_b >= 4:
                scores[2] += 1.6

        op = int(scores.argmax())
        next_states = {}
        for (ends_in_digit, used_operator), (score, prefix) in states.items():
            choices = [((True, used_operator), score + float(digits[index, d]), prefix + str(d))]
            if ends_in_digit and index < len(masks) - 1:
                choices.append(((False, True), score + float(scores[op]) + bias, prefix + OPERATORS[op]))
            for key, new_score, text in choices:
                if key not in next_states or new_score > next_states[key][0]:
                    next_states[key] = new_score, text
        states = next_states
    return states[(True, True)][1]


def calculate(expression):
    expression = re.sub(r"\s+", "", expression.translate(str.maketrans("−×÷", "-*/")))
    if len(expression) > 64 or not EXPRESSION.fullmatch(expression):
        raise ValueError("예시처럼 정수와 연산기호를 입력해 주세요. 예 35−27, 9+3−3, 2+3×4")
    parts = re.split(r"([+*/-])", expression)
    total, term, sign = Fraction(0), Fraction(int(parts[0])), 1
    for op, number in zip(parts[1::2], parts[2::2]):
        value = int(number)
        if op == "*":
            term *= value
        elif op == "/":
            term /= value
        else:
            total += sign * term
            term = Fraction(value)
            sign = 1 if op == "+" else -1
    return expression, total + sign * term


def main():
    st.set_page_config(page_title="손글씨 사칙연산 계산기")
    st.title("손글씨 사칙연산 계산기")
    st.write("흰 종이에 숫자와 기호가 서로 닿지 않게 한 줄로 써 주세요.")
    uploaded = st.file_uploader("수식 사진 올리기", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return

    raw = uploaded.getvalue()
    photo = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        st.error("사진을 열 수 없어요.")
        return
    st.image(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), caption="올린 사진")
    boxes, masks = segment(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY))
    if not 3 <= len(boxes) <= 64:
        st.error(f"글씨가 {len(boxes)}조각으로 잡혔어요. 여백을 줄이고 각 글자를 띄워 써 주세요.")
        return
    try:
        prediction = recognize(masks, boxes, *load_models(PROJECT))
    except (OSError, RuntimeError) as error:
        st.error(f"모델을 불러오거나 실행할 수 없어요. {error}")
        return

    preview = photo.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(preview, (x1, y1), (x2 - 1, y2 - 1), (0, 150, 0), 3)
    st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="인식에 사용한 글자 위치")
    with st.expander("모델이 실제로 본 28×28 이미지"):
        st.image(
            [normalize(mask) for mask in masks],
            caption=[f"{i}번째 조각" for i in range(1, len(masks) + 1)],
            width=80,
        )
    st.metric("자동 인식", prediction.translate(DISPLAY))
    with st.form("calculate"):
        expression = st.text_input("인식한 수식 확인 또는 수정",
                                   value=prediction.translate(DISPLAY),
                                   key=hashlib.sha256(raw).hexdigest())
        submitted = st.form_submit_button("계산하기", type="primary")
    if submitted:
        try:
            text, result = calculate(expression)
        except ZeroDivisionError:
            st.error("0으로 나눌 수 없어요.")
        except ValueError as error:
            st.error(str(error))
        else:
            st.metric("계산 결과", f"{text.translate(DISPLAY)} = {result}")


if __name__ == "__main__":
    main()
