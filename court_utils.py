import json
import os
import cv2
import numpy as np
import config


def _line_eq(seg):
    x1, y1, x2, y2 = seg
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    return np.array([a, b, c], dtype=np.float64)


def _intersect(s1, s2):
    p = np.cross(_line_eq(s1), _line_eq(s2))
    if abs(p[2]) < 1e-6:
        return None
    return [float(p[0] / p[2]), float(p[1] / p[2])]


def _x_at_y(seg, y_val):
    x1, y1, x2, y2 = seg
    if abs(y2 - y1) < 1e-6:
        return (x1 + x2) / 2.0
    return x1 + (y_val - y1) * (x2 - x1) / (y2 - y1)


def detect_half_court_from_frame(frame):
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 1. Lay mau tham san chu dao o vung giua-duoi khung hinh
    patch = hsv[int(h * 0.60):int(h * 0.86), int(w * 0.35):int(w * 0.65)]
    med_h, med_s, med_v = np.median(patch.reshape(-1, 3), axis=0)
    if med_s < 20 or med_v < 35:
        return None

    dh = np.abs(hsv[:, :, 0].astype(np.int16) - int(med_h))
    dh = np.minimum(dh, 180 - dh)
    mat_mask = ((dh < 20) & (hsv[:, :, 1] > max(20, med_s * 0.40)) & (hsv[:, :, 2] > 35)).astype(np.uint8) * 255

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_CLOSE, k_close)
    mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(mat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.08 * w * h:
        return None

    court_region = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(court_region, [largest], -1, 255, -1)
    court_region_dil = cv2.dilate(court_region, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))

    # 2. Tach vach ke trang ben trong tham san (ket hop nguong sang + Top-Hat chong anh sang yeu)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    bright_thresh = min(185, max(140, int(med_v) + 32))
    white_mask = (
        ((gray > bright_thresh) | (tophat > 28))
        & (hsv[:, :, 1] < 95)
        & (court_region_dil > 0)
    ).astype(np.uint8) * 255

    edges = cv2.Canny(white_mask, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=max(50, int(0.07 * w)),
        minLineLength=max(55, int(0.12 * w)),
        maxLineGap=25,
    )
    if lines is None:
        return None

    horiz_lines, left_lines, right_lines = [], [], []
    cx = w / 2.0

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        angle = float(np.degrees(np.arctan2(abs(dy), abs(dx))))
        if angle < 4.5:
            ym = (y1 + y2) / 2.0
            horiz_lines.append((ym, length, (x1, y1, x2, y2)))
        elif 35 < angle < 80:
            if dy < 0:
                x1, y1, x2, y2 = x2, y2, x1, y1
            xm = (x1 + x2) / 2.0
            if x2 < x1 and xm < cx:
                left_lines.append((xm, length, (x1, y1, x2, y2)))
            elif x2 > x1 and xm > cx:
                right_lines.append((xm, length, (x1, y1, x2, y2)))

    if not horiz_lines or not left_lines or not right_lines:
        return None

    left_outer = min(left_lines, key=lambda item: _x_at_y(item[2], h * 0.9))[2]
    right_outer = max(right_lines, key=lambda item: _x_at_y(item[2], h * 0.9))[2]

    ys_mat, _ = np.where(court_region > 0)
    y_min_mat, y_max_mat = int(ys_mat.min()), int(ys_mat.max())
    mat_h = max(1, y_max_mat - y_min_mat)

    top_cands = [item for item in horiz_lines if y_min_mat - 15 <= item[0] <= y_min_mat + 0.25 * mat_h]
    bot_cands = [item for item in horiz_lines if y_max_mat - 0.22 * mat_h <= item[0] <= y_max_mat + 10]
    if not top_cands or not bot_cands:
        return None

    # Trong cac duong dai >= 60% do dai lon nhat, chon bien xa nhat (tren cung / duoi cung)
    max_top_len = max(item[1] for item in top_cands)
    max_bot_len = max(item[1] for item in bot_cands)
    top_long = [item for item in top_cands if item[1] >= 0.55 * max_top_len]
    bot_long = [item for item in bot_cands if item[1] >= 0.55 * max_bot_len]
    top_line = min(top_long, key=lambda item: item[0])[2]
    bot_line = max(bot_long, key=lambda item: item[0])[2]

    far_l = _intersect(top_line, left_outer)
    far_r = _intersect(top_line, right_outer)
    near_r = _intersect(bot_line, right_outer)
    near_l = _intersect(bot_line, left_outer)
    if None in (far_l, far_r, near_r, near_l):
        return None

    # Kiem tra tinh hop le hinh thang san (2 day gan ngang va mo rong xuong duoi)
    far_w = far_r[0] - far_l[0]
    near_w = near_r[0] - near_l[0]
    if far_w < 0.15 * w or near_w <= far_w * 1.15 or near_r[1] <= far_r[1] + 0.15 * h:
        return None
    if abs(far_l[1] - far_r[1]) > 0.04 * h or abs(near_l[1] - near_r[1]) > 0.04 * h:
        return None
    if near_l[0] < -0.1 * w or near_r[0] > 1.1 * w:
        return None

    full_src = np.array([far_l, far_r, near_r, near_l], dtype=np.float32)
    full_dst = np.array([[0.0, 0.0], [config.COURT_W, 0.0], [config.COURT_W, 13.40], [0.0, 13.40]], dtype=np.float32)
    H_full, _ = cv2.findHomography(full_src, full_dst)
    if H_full is None:
        return None
    H_inv = np.linalg.inv(H_full)

    mid_dst = np.array([[[0.0, config.HALF_L]], [[config.COURT_W, config.HALF_L]]], dtype=np.float32)
    mid_px = cv2.perspectiveTransform(mid_dst, H_inv).reshape(-1, 2)
    half_corners = np.array([mid_px[0], mid_px[1], near_r, near_l], dtype=np.float32)
    return half_corners


def get_corners_json_path(video_path):
    """Tra ve duong dan file luu 4 goc san RIENG cho tung video."""
    stem = os.path.splitext(os.path.basename(video_path))[0]
    per_video = os.path.join(config.BASE_DIR, f"court_points_{stem}.json")
    # Tuong thich nguoc cho input_match.mp4 neu da co court_points.json cu
    if not os.path.exists(per_video) and stem == "input_match" and os.path.exists(config.CORNERS_JSON):
        return config.CORNERS_JSON
    return per_video


def auto_detect_half_court(video_path, save_path=None):
    """Quet vai khung hinh dai dien trong video de lay trung vi 4 goc nua san chinh xac nhat."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
    sample_indices = np.linspace(min(30, total - 1), max(30, int(total * 0.45)), 12, dtype=int)

    detections = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        corners = detect_half_court_from_frame(frame)
        if corners is not None:
            detections.append(corners)
        if len(detections) >= 5:
            break
    cap.release()

    if not detections:
        return None

    median_corners = np.median(np.stack(detections, axis=0), axis=0).astype(np.float32)
    pts_list = [[int(round(x)), int(round(y))] for x, y in median_corners]
    out_json = save_path or get_corners_json_path(video_path)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(pts_list, f)
    print(f"[AUTO] Da tu dong nhan dien 4 goc NUA SAN tu {len(detections)} khung hinh -> '{os.path.basename(out_json)}': {pts_list}")
    return median_corners


def select_court_corners(frame, save_path=None, prefill_points=None):
    """
    Mo cua so xem truoc & chon 4 goc ngoai cung cua NUA SAN GAN cho video hien tai.
    - Neu co prefill_points (tu dong nhan dien san): hien san len khung hinh,
      dung thi bam ENTER/SPACE ngay, lech thi bam R de click lai 4 goc!
    """
    points = [[int(round(x)), int(round(y))] for x, y in prefill_points] if prefill_points is not None else []
    labels = ["1: Luoi-Trai", "2: Luoi-Phai", "3: Goc-San-Phai", "4: Goc-San-Trai"]
    win_name = "Xac nhan / Chon 4 goc NUA SAN GAN (R: chon lai | ENTER/SPACE: xac nhan)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        display = frame.copy()
        if len(points) == 4:
            overlay = display.copy()
            poly = np.array(points, np.int32)
            cv2.fillPoly(overlay, [poly], (0, 200, 0))
            display = cv2.addWeighted(overlay, 0.20, display, 0.80, 0)
            cv2.polylines(display, [poly], isClosed=True, color=(0, 255, 0), thickness=2)
        elif len(points) >= 2:
            cv2.polylines(display, [np.array(points, np.int32)], isClosed=False, color=(0, 255, 0), thickness=2)

        for i, (px, py) in enumerate(points):
            cv2.circle(display, (px, py), 6, (0, 0, 255), -1)
            cv2.putText(display, labels[i], (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        hint = (
            f"Click goc {len(points)+1}/4: {labels[len(points)]} (R: reset)"
            if len(points) < 4
            else "Du 4/4 goc! ENTER: Xac nhan chay | R: Chon lai 4 goc cho video nay"
        )
        cv2.rectangle(display, (10, 10), (840, 46), (0, 0, 0), -1)
        cv2.putText(display, hint, (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)

        cv2.imshow(win_name, display)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key in (13, 32) and len(points) == 4:
            break
        elif key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Nguoi dung da huy chon goc san.")

    cv2.destroyAllWindows()
    out_json = save_path or config.CORNERS_JSON
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(points, f)
    print(f"[INFO] Da luu 4 goc NUA SAN rieng cho video vao '{os.path.basename(out_json)}'.")
    return np.array(points, dtype=np.float32)


def get_homography_and_polygon(video_path=None, auto=True, confirm_gui=False, force_reselect=False):
    """
    Tra ve (H, src_points) cho NUA SAN GAN, luu rieng cho tung video (court_points_<ten_video>.json).
    - auto=True, confirm_gui=False: tu dong hoan toan (khong bat cua so neu tu dong tim duoc).
    - confirm_gui=True (dung trong chon_video_va_chay.py): mo cua so xem truoc khung xanh;
      neu khung xanh da dung thi bam ENTER ngay, neu lech thi bam R de click lai 4 goc rieng!
    """
    video_path = video_path or config.VIDEO_PATH
    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"Khong tim thay video: {video_path}\n"
            f"Hay dat file video vao: {config.BASE_DIR}"
        )

    corners_path = get_corners_json_path(video_path)
    src_points = None

    if not force_reselect and os.path.exists(corners_path):
        with open(corners_path, "r", encoding="utf-8") as f:
            pts = json.load(f)
        if len(pts) == 4:
            src_points = np.array(pts, dtype=np.float32)
            print(f"[INFO] Da tai 4 goc san da luu cua video tu '{os.path.basename(corners_path)}'.")

    if src_points is None and auto:
        src_points = auto_detect_half_court(video_path, save_path=corners_path)

    if confirm_gui or src_points is None:
        if src_points is None and auto and not confirm_gui:
            print("[WARN] Khong tu dong tim thay 4 goc san, chuyen sang che do click tay du phong...")
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 200
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(150, max(0, total // 10)))
        ret, sample_frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError("Khong doc duoc frame de chon 4 goc san.")
        src_points = select_court_corners(sample_frame, save_path=corners_path, prefill_points=src_points)

    H, _ = cv2.findHomography(src_points, config.DST_POINTS)
    print("[INFO] Ma tran Homography H (Nua san 3x3):\n", np.round(H, 6))
    return H, src_points


def is_in_half_court(xm, ym):
    """Kiem tra toa do met (xm, ym) co nam trong nua san hop le hay khong."""
    return (
        -config.MARGIN_SIDE_M <= xm <= config.COURT_W + config.MARGIN_SIDE_M
        and -config.MARGIN_NET_M <= ym <= config.HALF_L + config.MARGIN_BACK_M
    )


def filter_player_boxes(boxes, H):
    """
    Loc danh sach bounding box tu YOLOv8 de CHI GIU VAN DONG VIEN TRONG NUA SAN:
    1. Quy doi trung diem day giay (fx, fy) qua Homography H sang met (xm, ym).
    2. Loai bo moi doi tuong ngoai bien chat che (trong tai, giam bien, khan gia, ben kia luoi).
    3. Sap xep theo do tin cay giam dan va giu toi da MAX_PLAYERS.
    """
    if boxes is None or len(boxes) == 0:
        return []

    xyxy_arr = boxes.xyxy.cpu().numpy()
    conf_arr = boxes.conf.cpu().numpy()

    candidates = []
    for box, conf in zip(xyxy_arr, conf_arr):
        x1, y1, x2, y2 = box[:4]
        fx = float((x1 + x2) / 2.0)
        fy = float(y2)

        pt_src = np.array([[[fx, fy]]], dtype=np.float32)
        xm, ym = cv2.perspectiveTransform(pt_src, H).reshape(2)
        xm, ym = float(xm), float(ym)

        if is_in_half_court(xm, ym):
            candidates.append({
                "xyxy": (int(x1), int(y1), int(x2), int(y2)),
                "conf": float(conf),
                "foot_px": (int(fx), int(fy)),
                "foot_m": (xm, ym),
            })

    candidates.sort(key=lambda item: item["conf"], reverse=True)
    return candidates[:config.MAX_PLAYERS]


def draw_half_court_mpl(ax, line_color="#ffffff", bg_color="#3a9d6a", outer_color="#e2e2e2", net_color="#5c4338"):
    """Ve so do NUA SAN GAN chuan BWF (6.10 m x 6.70 m) theo phong cach anh mau."""
    from matplotlib.patches import Rectangle

    w = config.COURT_W
    h = config.HALF_L
    sm = config.SINGLE_MARGIN
    ss = config.SHORT_SERVICE_DIST
    lb = config.LONG_SERVICE_BACK
    cx = w / 2.0
    lw = 2.0

    ax.set_facecolor(outer_color)
    ax.add_patch(Rectangle((0, 0), w, h, facecolor=bg_color, edgecolor="none", zorder=0))

    ax.plot([0, w, w, 0, 0], [0, 0, h, h, 0], color=line_color, lw=lw + 0.3, zorder=3)
    ax.plot([sm, sm], [0, h], color=line_color, lw=lw, zorder=3)
    ax.plot([w - sm, w - sm], [0, h], color=line_color, lw=lw, zorder=3)
    ax.plot([0, w], [ss, ss], color=line_color, lw=lw, zorder=3)
    ax.plot([0, w], [h - lb, h - lb], color=line_color, lw=lw, zorder=3)
    ax.plot([cx, cx], [ss, h], color=line_color, lw=lw, zorder=3)
    ax.plot([-0.06, w + 0.06], [0, 0], color=net_color, lw=3.2, zorder=4)

    ax.set_xlim(-0.35, w + 0.35)
    ax.set_ylim(h + 0.35, -0.35)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_player_box_and_foot(frame, x1, y1, x2, y2):
    """Ve bbox do + dau chan xanh la cho VDV hop le trong nua san."""
    fx = int((x1 + x2) / 2)
    fy = int(y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.ellipse(frame, (fx, fy), (18, 7), 0, 0, 360, (0, 255, 0), -1)
    cv2.circle(frame, (fx, fy), 4, (0, 120, 0), -1)
    return fx, fy


def make_gaussian_kernel(radius, sigma):
    """Tao nhan Gaussian 2D nho, sac net cho live heatmap."""
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    return np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2)).astype(np.float32)


def add_heat_point(heat_acc, px, py, kernel, radius):
    """Cong nhan Gaussian tai toa do pixel (px, py) tren ban do nhiet tich luy."""
    h, w = heat_acc.shape
    x1 = max(0, px - radius)
    y1 = max(0, py - radius)
    x2 = min(w, px + radius + 1)
    y2 = min(h, py + radius + 1)
    if x1 >= x2 or y1 >= y2:
        return

    kx1 = x1 - (px - radius)
    ky1 = y1 - (py - radius)
    kx2 = kx1 + (x2 - x1)
    ky2 = ky1 + (y2 - y1)
    heat_acc[y1:y2, x1:x2] += kernel[ky1:ky2, kx1:kx2]


def _make_reference_lut_bgr():
    anchors = np.array([
        [0.00,  30, 115, 184],
        [0.28,  33, 143, 199],
        [0.50,  31, 199, 173],
        [0.72, 204, 212,  41],
        [0.87, 219, 122,  26],
        [1.00, 173,  56,  20],
    ], dtype=np.float32)
    xs = anchors[:, 0]
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    grid = np.linspace(0.0, 1.0, 256)
    lut[:, 0, 2] = np.clip(np.interp(grid, xs, anchors[:, 1]), 0, 255).astype(np.uint8)
    lut[:, 0, 1] = np.clip(np.interp(grid, xs, anchors[:, 2]), 0, 255).astype(np.uint8)
    lut[:, 0, 0] = np.clip(np.interp(grid, xs, anchors[:, 3]), 0, 255).astype(np.uint8)
    return lut


REF_LUT_BGR = _make_reference_lut_bgr()


def render_live_heatmap_panel(canvas_h, heat_acc, to_px, canvas_w, curr_pts_m=None, t_sec=0.0, total_pts=0, speed_x=1):
    """Ve bang NUA SAN 2D ben phai voi live heatmap log1p + percentile 98.5%."""
    base = np.full((canvas_h, canvas_w, 3), (226, 226, 226), dtype=np.uint8)
    tl = to_px(0, 0)
    br = to_px(config.COURT_W, config.HALF_L)
    cv2.rectangle(base, tl, br, (106, 157, 58), -1)

    court_mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    court_mask[tl[1]:br[1] + 1, tl[0]:br[0] + 1] = True

    nz = heat_acc[(heat_acc > 1e-4) & court_mask]
    if nz.size > 0:
        heat_log = np.log1p(heat_acc * 0.9)
        nz_log = heat_log[(heat_acc > 1e-4) & court_mask]
        vmax = float(np.percentile(nz_log, 98.5))
        if total_pts < 30:
            vmax = max(vmax, 1.35)

        if vmax > 0:
            norm_vis = np.power(np.clip(heat_log / vmax, 0.0, 1.0), 0.85)
            heat_u8 = (norm_vis * 255).astype(np.uint8)
            colormap = cv2.LUT(cv2.cvtColor(heat_u8, cv2.COLOR_GRAY2BGR), REF_LUT_BGR)

            mask = (norm_vis > 0.10) & court_mask
            alpha = np.zeros((canvas_h, canvas_w, 1), dtype=np.float32)
            alpha[mask] = np.clip(0.58 + norm_vis[mask] * 0.34, 0.58, 0.90)[:, None]
            base = (colormap.astype(np.float32) * alpha + base.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

    white = (255, 255, 255)
    w = config.COURT_W
    h = config.HALF_L
    sm = config.SINGLE_MARGIN
    ss = config.SHORT_SERVICE_DIST
    lb = config.LONG_SERVICE_BACK
    cx = w / 2.0

    cv2.rectangle(base, to_px(0, 0), to_px(w, h), white, 2)
    cv2.line(base, to_px(sm, 0), to_px(sm, h), white, 2)
    cv2.line(base, to_px(w - sm, 0), to_px(w - sm, h), white, 2)
    cv2.line(base, to_px(0, ss), to_px(w, ss), white, 2)
    cv2.line(base, to_px(0, h - lb), to_px(w, h - lb), white, 2)
    cv2.line(base, to_px(cx, ss), to_px(cx, h), white, 2)
    cv2.line(base, to_px(-0.08, 0), to_px(w + 0.08, 0), (56, 67, 92), 4)

    if curr_pts_m:
        for xm, ym in curr_pts_m:
            cv2.circle(base, to_px(xm, ym), 7, (0, 0, 255), -1)
            cv2.circle(base, to_px(xm, ym), 9, white, 2)

    cv2.putText(
        base,
        f"LIVE HEATMAP ({speed_x}x) | {t_sec:5.1f}s | N={total_pts}",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (45, 45, 45),
        2,
    )
    return base
