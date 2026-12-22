import argparse
import csv
import importlib
import os
import time
import cv2
from ultralytics import YOLO

import config
import court_utils


def process_video(video_path=None, auto=True):
    video_path = video_path or config.VIDEO_PATH
    if not os.path.exists(config.MODEL_WEIGHTS):
        raise FileNotFoundError(
            f"Khong tim thay file weights: {config.MODEL_WEIGHTS}\n"
            "Hay chay 3_train_yolo.py (hoac copy best.pt vao thu muc weights/)."
        )

    H, _ = court_utils.get_homography_and_polygon(video_path, auto=auto)
    model = YOLO(config.MODEL_WEIGHTS)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    rows = []
    frame_idx = 0
    processed = 0
    t_start = time.time()

    print(
        f"[INFO] Quet NUA SAN GAN: {total_frames} frames (~{total_frames/fps/60:.1f} phut) "
        f"| stride={config.FRAME_STRIDE} | max_players={config.MAX_PLAYERS}..."
    )

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % config.FRAME_STRIDE == 0:
            processed += 1
            results = model.predict(frame, conf=config.CONF_THRESHOLD, verbose=False)
            players = court_utils.filter_player_boxes(results[0].boxes, H)

            t_sec = round(frame_idx / fps, 2)
            for p in players:
                xm, ym = p["foot_m"]
                rows.append((frame_idx, t_sec, xm, ym))

        frame_idx += 1
        if frame_idx % 500 == 0:
            print(f"  -> Da duyet {frame_idx}/{total_frames} frames | Thu duoc {len(rows)} diem hop le")

    cap.release()
    elapsed = time.time() - t_start
    print(f"[INFO] Hoan tat trong {elapsed:.1f}s | Da xu ly {processed} frames ({processed/max(elapsed,1e-6):.1f} FPS)")

    with open(config.CSV_OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_idx", "time_sec", "x_m", "y_m"])
        writer.writerows(rows)

    print(f"[DONE] Da luu {len(rows)} diem NUA SAN vao '{config.CSV_OUTPUT}'.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", nargs="?", default=config.VIDEO_PATH)
    parser.add_argument("--manual", action="store_true", help="Click tay 4 goc san thay vi tu dong")
    args = parser.parse_args()

    process_video(args.video, auto=not args.manual)
    plotter = importlib.import_module("5_plot_heatmap")
    plotter.main()


if __name__ == "__main__":
    main()
