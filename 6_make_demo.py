import argparse
import os
import cv2
import numpy as np
from ultralytics import YOLO

import config
import court_utils

DEMO_SPEED_X = 3
DEMO_VIDEO_LEN_SEC = 60


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", default=config.VIDEO_PATH)
    parser.add_argument("--manual", action="store_true", help="Click tay 4 goc san thay vi tu dong")
    args = parser.parse_args()

    if not os.path.exists(config.MODEL_WEIGHTS):
        raise FileNotFoundError(
            f"Khong tim thay file weights: {config.MODEL_WEIGHTS}\n"
            "Hay chay 3_train_yolo.py truoc."
        )

    H, court_poly = court_utils.get_homography_and_polygon(args.video, auto=not args.manual)
    poly_int = court_poly.astype(np.int32)
    model = YOLO(config.MODEL_WEIGHTS)
    cap = cv2.VideoCapture(args.video)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    speed_x = 1 if (total_frames / fps) <= 90 else DEMO_SPEED_X
    max_out_frames = int(fps * DEMO_VIDEO_LEN_SEC)

    pad = 45
    scale = (vid_h - 2 * pad) / config.HALF_L
    canvas_w = int(config.COURT_W * scale) + 2 * pad

    def to_px(xm, ym):
        return (int(pad + xm * scale), int(pad + ym * scale))

    heat_acc = np.zeros((vid_h, canvas_w), dtype=np.float32)
    sigma = max(5.5, 0.08 * scale)
    radius = int(np.ceil(3.0 * sigma))
    kernel = court_utils.make_gaussian_kernel(radius=radius, sigma=sigma)

    out_w = vid_w + canvas_w
    writer = cv2.VideoWriter(
        config.DEMO_VIDEO_OUT,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, vid_h),
    )

    frame_idx = 0
    written_frames = 0
    total_pts = 0
    print(f"[INFO] Dang xuat video demo CHI TIET ({DEMO_VIDEO_LEN_SEC}s @ {speed_x}x) -> '{config.DEMO_VIDEO_OUT}'...")

    while cap.isOpened() and written_frames < max_out_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % speed_x == 0:
            cv2.polylines(frame, [poly_int], isClosed=True, color=(0, 255, 0), thickness=2)

            results = model.predict(frame, conf=config.CONF_THRESHOLD, verbose=False)
            players = court_utils.filter_player_boxes(results[0].boxes, H)

            curr_pts_m = []
            for p in players:
                x1, y1, x2, y2 = p["xyxy"]
                court_utils.draw_player_box_and_foot(frame, x1, y1, x2, y2)
                xm, ym = p["foot_m"]
                curr_pts_m.append((xm, ym))

                px, py = to_px(xm, ym)
                court_utils.add_heat_point(heat_acc, px, py, kernel, radius)
                total_pts += 1

            t_sec = frame_idx / fps
            court_panel = court_utils.render_live_heatmap_panel(
                vid_h, heat_acc, to_px, canvas_w,
                curr_pts_m=curr_pts_m, t_sec=t_sec, total_pts=total_pts, speed_x=speed_x,
            )
            writer.write(np.hstack([frame, court_panel]))
            written_frames += 1

            if written_frames % 100 == 0:
                print(f"  -> Da render {written_frames}/{max_out_frames} frames (t_tran={t_sec:.1f}s) | N={total_pts} diem")

        frame_idx += 1

    cap.release()
    writer.release()
    print(f"[DONE] Da xuat video demo '{config.DEMO_VIDEO_OUT}' ({written_frames} frames, ~{written_frames/fps:.1f}s).")


if __name__ == "__main__":
    main()
