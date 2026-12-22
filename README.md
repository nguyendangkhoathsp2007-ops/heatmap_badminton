# Heatmap Vùng Hoạt Động Các Vận Động Viên Cầu Lông (Nửa Sân)

Đề tài cuối kỳ môn **Nhập môn Trí tuệ Nhân tạo**: tự động nhận diện vận động viên cầu lông từ video trận đấu góc quay nghiêng (phía sau sân), **tự động phát hiện 4 góc sân**, quy đổi tọa độ bàn chân về mặt phẳng sân 2D chuẩn BWF bằng phép biến đổi phối cảnh **Homography**, lọc bỏ trọng tài/giám biên/khán giả và xuất **video demo live heatmap** cùng **ảnh bản đồ nhiệt nửa sân** (`6.10 m × 6.70 m`).

> Hệ thống **không sử dụng** các thư viện ước lượng tư thế dựng sẵn (như MediaPipe, OpenPose). Dữ liệu được nhóm tự trích xuất, gán nhãn và huấn luyện mô hình **YOLOv8** riêng (`weights/best.pt`).

---

## Thành viên nhóm

| STT | Họ và tên |
| :---: | :--- |
| 1 | Nguyễn Đăng Khoa |
| 2 | Phạm Hùng Khổng |
| 3 | Phạm Trọng Nguyên |
| 4 | Lê Trung Nghĩa |
| 5 | Hồ Đoàn Nhựt Thắng |

---

## Video đầu vào (`input_match.mp4`)

Tải video trận đấu mẫu tại Google Drive và đặt vào thư mục dự án với tên **`input_match.mp4`**:

- [Tải input_match.mp4 trên Google Drive](https://drive.google.com/file/d/15hz9fopXnDSesXC7Bl0cKgY1_Wnf7jju/view?usp=sharing)

---

## Cấu trúc thư mục dự án

```text
badminton_heatmap/
├── run_auto.py              # CHẠY TỰ ĐỘNG 1 LỆNH: đưa video vào -> tự ra demo + heatmap (không cần train lại)
├── config.py                # Cấu hình đường dẫn, kích thước nửa sân BWF & biên lọc trọng tài
├── court_utils.py           # Tự động nhận diện 4 góc sân, Homography, lọc VĐV & vẽ sân 2D
├── 1_extract_frames.py      # [Training] Trích xuất khung hình từ video để tạo dataset
├── 2_auto_label.py          # [Training] Tự động gán nhãn class 'player' (chỉ trong nửa sân, lọc trọng tài)
├── 3_train_yolo.py          # [Training] Huấn luyện & đánh giá mô hình YOLOv8, xuất weights/best.pt
├── 4_process_video.py       # Quét video, quy đổi tọa độ bàn chân & lưu foot_points.csv
├── 5_plot_heatmap.py        # Tạo ảnh heatmap mượt từ foot_points.csv & in % vùng hoạt động
├── 6_make_demo.py           # Tạo riêng video demo (< 2 phút) có live heatmap trực tiếp
├── dataset/                 # Tập dữ liệu train/val và file data.yaml
├── dataset_raw/             # Ảnh thô trích xuất từ video
├── weights/
│   └── best.pt              # Trọng số mô hình AI đã huấn luyện sẵn
├── runs/                    # Log và kết quả quá trình huấn luyện
├── court_points.json        # Tọa độ 4 góc nửa sân tự động nhận diện được
├── foot_points.csv          # Tọa độ bàn chân sau khi quy đổi Homography (đơn vị: mét)
├── output_heatmap_half.png  # Ảnh heatmap nửa sân đầu ra
└── README.md
```

---

## Cài đặt môi trường

```bash
pip install ultralytics opencv-python numpy matplotlib seaborn
```

---

## Phần A: Chạy tự động trên bất kỳ video mới nào (Khuyên dùng khi chấm bài)

Khi đã có sẵn mô hình AI **`weights/best.pt`**, bạn **KHÔNG cần** chạy lại các bước cắt ảnh, gán nhãn hay huấn luyện (`1` → `3`). Chỉ cần đưa video mới vào và chạy đúng **1 lệnh**:

```bash
python run_auto.py
```

Hoặc truyền thẳng đường dẫn video bất kỳ:

```bash
python run_auto.py duong_dan_video_moi.mp4
```

Hệ thống sẽ tự động hoàn toàn từ đầu đến cuối:
1. Dùng mô hình AI `weights/best.pt` đã train sẵn (không train lại).
2. Tự động nhận diện 4 góc nửa sân gần từ video (không cần click chuột; hỗ trợ `--manual` nếu muốn chọn tay).
3. Quét 1 lượt để xuất đồng thời video live heatmap (`demo_output.mp4`), file tọa độ (`foot_points.csv`) và ảnh kết quả (`output_heatmap_half.png`).

---

## Phần B: Quy trình tự chuẩn bị dữ liệu & huấn luyện lại AI (chỉ làm 1 lần)

Chỉ chạy các bước dưới đây nếu muốn tự trích xuất dữ liệu và huấn luyện lại `weights/best.pt` trên bộ dữ liệu mới:

1. **`python 1_extract_frames.py`** — Cắt ảnh định kỳ mỗi `1.5s` vào `dataset_raw/images/`.
2. **`python 2_auto_label.py`** — Lọc vùng sân bằng Homography, tạo nhãn lớp `player` và `dataset/data.yaml`.
3. **`python 3_train_yolo.py`** — Huấn luyện YOLOv8n và xuất `weights/best.pt`.

*(Hoặc có thể chạy lẻ từng bước sau khi đã có `best.pt`: `python 4_process_video.py`, `python 5_plot_heatmap.py`.)*

---

## Kết quả hiện tại

Thống kê vùng hoạt động trên nửa sân gần (tổng **4070 điểm** hợp lệ từ `foot_points.csv`):

| Khu vực | Phạm vi so với lưới | Tỉ lệ (%) |
| :--- | :---: | :---: |
| Vùng trước (sát lưới) | `0.00 m – 1.98 m` | **0.7%** |
| Vùng giữa (phòng thủ) | `1.98 m – 4.50 m` | **65.7%** |
| Vùng sau (cuối sân) | `> 4.50 m` | **33.6%** |

![heatmap các vận động viên nửa sân cầu](output_heatmap_half.png)
