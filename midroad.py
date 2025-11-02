# lane_video.py
import cv2
import numpy as np
from collections import deque

# ============ 參數 ============
VIDEO_PATH = r"D:\Downloooad\LaneVideo.mp4"   # 改成 0 可用攝影機
OUTPUT_PATH = r"/mnt/data/LaneVideo_out.mp4"

# HLS 白色遮罩
LOWER_WHITE = np.array([0, 180, 0], dtype=np.uint8)
UPPER_WHITE = np.array([180, 255, 130], dtype=np.uint8)

# 邊緣 & 形態學
CANNY_LOW, CANNY_HIGH = 50, 150
DILATE_ITERS, ERODE_ITERS = 1, 1

# Hough
HOUGH_RHO = 1
HOUGH_THETA = np.pi / 180
HOUGH_THRES = 30
HOUGH_MINLEN = 40
HOUGH_MAXGAP = 100

# 線段過濾
MIN_ABS_SLOPE = 0.35

# 目標底部 x
TARGET_LEFT_X_FRAC  = 0.35
TARGET_RIGHT_X_FRAC = 0.63
TOLERANCE_FRAC      = 0.12

# 多邊形上緣
TOP_Y_FRAC = 0.78

# 時間平滑
SMOOTH_ALPHA = 0.5

# —— 中線參數 —— #
CENTER_LINE_FRAC = 0.10   # 中線長度 = 車道軸向長度 * 這個比例
CENTER_LINE_MIN  = 14     # 中線最短像素
BOTTOM_MARGIN    = 12     # 中線尾端距底邊的距離
CENTER_THICK_OUTLINE = 8  # 外框
CENTER_THICK_RED     = 5  # 內紅線

# ===== 輸出尺寸 / FPS 控制 =====
OUTPUT_SCALE = 0.60       # 輸出解析度縮放（0.6=60%）
OUTPUT_MAX_WIDTH = None   # 也可限制最寬，例如 960；不用就 None
OUTPUT_FPS_LIMIT = 24     # 輸出 FPS 上限（會自動丟幀）
DISPLAY_SCALE = 0.70      # 視窗顯示縮放（不影響輸出檔）

def _compute_out_size(w, h):
    scale = OUTPUT_SCALE
    if OUTPUT_MAX_WIDTH:
        scale = min(scale, OUTPUT_MAX_WIDTH / float(w))
    out_w = max(2, int(w * scale)) // 2 * 2  # 取偶數，避免編碼器出錯
    out_h = max(2, int(h * scale)) // 2 * 2
    return out_w, out_h

# ============ 小工具 ============
def build_roi_mask(h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    road_roi = np.array([
        [int(0.05*w), h],
        [int(0.95*w), h],
        [int(0.62*w), int(0.55*h)],
        [int(0.38*w), int(0.55*h)],
    ], np.int32)
    cv2.fillPoly(mask, [road_roi], 255)
    return mask

def pick_lines_closest_to_xbottom(lines, target_x, img_h, tol):
    scored = []
    for (x1, y1, x2, y2) in lines:
        if x2 == x1:  # 垂直跳過
            continue
        m = (y2 - y1) / (x2 - x1)
        if abs(m) < 1e-3:
            continue
        x_bottom = (img_h - y1) / m + x1
        scored.append((abs(x_bottom - target_x), (x1, y1, x2, y2)))
    if not scored:
        return []
    scored.sort(key=lambda x: x[0])
    best = [ln for d, ln in scored if d <= tol]
    if not best:
        best = [scored[0][1]]
    return best

def make_line_from_many(lines, y_bottom, y_top):
    if len(lines) == 0:
        return None
    xs, ys = [], []
    for x1, y1, x2, y2 in lines:
        xs += [x1, x2]
        ys += [y1, y2]
    m, b = np.polyfit(xs, ys, 1)  # y = m x + b
    if abs(m) < 1e-3:
        return None
    x_bottom = int((y_bottom - b) / m)
    x_top    = int((y_top    - b) / m)
    return (x_bottom, y_bottom, x_top, y_top)

def smooth_line(prev, new, alpha=SMOOTH_ALPHA):
    if new is None and prev is None:
        return None
    if new is None:
        return prev
    if prev is None:
        return new
    px1, py1, px2, py2 = prev
    nx1, ny1, nx2, ny2 = new
    sx1 = int(alpha*nx1 + (1-alpha)*px1)
    sy1 = int(alpha*ny1 + (1-alpha)*py1)
    sx2 = int(alpha*nx2 + (1-alpha)*px2)
    sy2 = int(alpha*ny2 + (1-alpha)*py2)
    return (sx1, sy1, sx2, sy2)

def _clip_xy(x, y, w, h):
    return int(np.clip(x, 0, w-1)), int(np.clip(y, 0, h-1))

def draw_lane(img, left_lane, right_lane):
    h, w = img.shape[:2]
    out = img.copy()
    if left_lane is None or right_lane is None:
        return out

    lx1, ly1, lx2, ly2 = left_lane
    rx1, ry1, rx2, ry2 = right_lane

    # 裁到畫面內
    lx1, ly1 = _clip_xy(lx1, ly1, w, h); lx2, ly2 = _clip_xy(lx2, ly2, w, h)
    rx1, ry1 = _clip_xy(rx1, ry1, w, h); rx2, ry2 = _clip_xy(rx2, ry2, w, h)

    lane_poly = np.array([[ [lx1, ly1], [rx1, ry1], [rx2, ry2], [lx2, ly2] ]], dtype=np.int32)

    # 綠色半透明
    tmp = out.copy()
    cv2.fillPoly(tmp, [lane_poly[0]], (0, 180, 0))
    out = cv2.addWeighted(out, 0.7, tmp, 0.3, 0)

    # —— 中線（沿車道軸向，短線）——
    bx, by = (lx1 + rx1) // 2, (ly1 + ry1) // 2  # 底邊中點
    tx, ty = (lx2 + rx2) // 2, (ly2 + ry2) // 2  # 上邊中點
    vx, vy = tx - bx, ty - by
    axis_len = max(1, int(np.hypot(vx, vy)))
    if axis_len == 0:
        cx = (lx1 + rx1) // 2
        y2 = min(h - 2, max(ly1, ry1) - 2)
        y1 = max(0, y2 - max(CENTER_LINE_MIN, int(0.1 * h)))
        cv2.line(out, (cx, y1), (cx, y2), (0, 0, 0), CENTER_THICK_OUTLINE, cv2.LINE_AA)
        cv2.line(out, (cx, y1), (cx, y2), (0, 0, 255), CENTER_THICK_RED, cv2.LINE_AA)
        return out

    ux, uy = vx / axis_len, vy / axis_len  # 單位向量（由底向上）
    L = max(CENTER_LINE_MIN, int(CENTER_LINE_FRAC * axis_len))
    x2 = bx + int(BOTTOM_MARGIN * ux); y2 = by + int(BOTTOM_MARGIN * uy)
    x1 = x2 + int(L * ux);            y1 = y2 + int(L * uy)
    x1, y1 = _clip_xy(x1, y1, w, h);  x2, y2 = _clip_xy(x2, y2, w, h)

    cv2.line(out, (x1, y1), (x2, y2), (0, 0, 0), CENTER_THICK_OUTLINE, cv2.LINE_AA)
    cv2.line(out, (x1, y1), (x2, y2), (0, 0, 255), CENTER_THICK_RED, cv2.LINE_AA)
    return out

# ============ 逐幀處理 ============
def process_frame(frame, roi_mask, prev_left, prev_right):
    h, w = frame.shape[:2]
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    white = cv2.inRange(hls, LOWER_WHITE, UPPER_WHITE)
    white = cv2.bitwise_and(white, roi_mask)

    edges = cv2.Canny(white, CANNY_LOW, CANNY_HIGH)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=DILATE_ITERS)
    edges = cv2.erode(edges, kernel, iterations=ERODE_ITERS)

    lines = cv2.HoughLinesP(edges, HOUGH_RHO, HOUGH_THETA,
                            threshold=HOUGH_THRES,
                            minLineLength=HOUGH_MINLEN,
                            maxLineGap=HOUGH_MAXGAP)

    raw_left, raw_right = [], []
    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) < MIN_ABS_SLOPE:
                continue
            (raw_left if slope < 0 else raw_right).append((x1, y1, x2, y2))

    target_left_x  = TARGET_LEFT_X_FRAC  * w
    target_right_x = TARGET_RIGHT_X_FRAC * w
    tol            = TOLERANCE_FRAC * w

    left_sel  = pick_lines_closest_to_xbottom(raw_left,  target_left_x,  h, tol)
    right_sel = pick_lines_closest_to_xbottom(raw_right, target_right_x, h, tol)

    bottom_y = h - 1
    top_y    = int(TOP_Y_FRAC * h)
    left_lane  = make_line_from_many(left_sel,  bottom_y, top_y)
    right_lane = make_line_from_many(right_sel, bottom_y, top_y)

    if left_lane is None and right_lane is not None:
        left_lane = (int(0.12*w), bottom_y, int(0.42*w), top_y)
    if right_lane is None and left_lane is not None:
        right_lane = (int(0.88*w), bottom_y, int(0.58*w), top_y)

    left_lane  = smooth_line(prev_left,  left_lane,  SMOOTH_ALPHA)
    right_lane = smooth_line(prev_right, right_lane, SMOOTH_ALPHA)

    out = draw_lane(frame, left_lane, right_lane)
    return out, left_lane, right_lane

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"無法開啟影片來源：{VIDEO_PATH}（若要用攝影機，將 VIDEO_PATH 改成 0）")
        return

    ok, frame = cap.read()
    if not ok:
        print("讀取第一幀失敗")
        cap.release()
        return

    h, w = frame.shape[:2]
    roi_mask = build_roi_mask(h, w)

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if not fps_in or fps_in <= 0 or np.isnan(fps_in):
        fps_in = 30.0

    out_w, out_h = _compute_out_size(w, h)
    fps_out = min(fps_in, float(OUTPUT_FPS_LIMIT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 若環境支援 H.264，可改 'avc1'
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps_out, (out_w, out_h))

    frame_stride = max(1, int(round(fps_in / fps_out)))  # 每幾幀寫一次（丟幀）
    frame_idx = 0

    prev_left, prev_right = None, None

    out, prev_left, prev_right = process_frame(frame, roi_mask, prev_left, prev_right)
    out_small = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_AREA)
    writer.write(out_small)
    disp = cv2.resize(out, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE, interpolation=cv2.INTER_AREA)
    cv2.imshow("lane result", disp)
    frame_idx += 1

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        out, prev_left, prev_right = process_frame(frame, roi_mask, prev_left, prev_right)

        if frame_idx % frame_stride == 0:
            out_small = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(out_small)

        disp = cv2.resize(out, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE, interpolation=cv2.INTER_AREA)
        cv2.imshow("lane result", disp)

        frame_idx += 1
        key = cv2.waitKey(int(1000 / fps_out)) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"已輸出：{OUTPUT_PATH}  (尺寸: {out_w}x{out_h}, FPS: {fps_out})")

if __name__ == "__main__":
    main()
