# Heatmap Vùng Hoạt Động Các Vận Động Viên Cầu Lông (Nửa Sân)

Đề tài cuối kỳ môn **Nhập môn Trí tuệ Nhân tạo**: tự động nhận diện vận động viên cầu lông từ video trận đấu góc quay nghiêng (phía sau sân), **tự động phát hiện 4 góc sân**, quy đổi tọa độ bàn chân về mặt phẳng sân 2D chuẩn BWF bằng phép biến đổi phối cảnh **Homography**, lọc bỏ trọng tài/giám biên/khán giả và xuất **video demo live heatmap** cùng **ảnh bản đồ nhiệt nửa sân** (`6.10 m × 6.70 m`).

> Hệ thống **không sử dụng** các thư viện ước lượng tư thế dựng sẵn (như MediaPipe, OpenPose). Dữ liệu được nhóm tự trích xuất, gán nhãn và huấn luyện mô hình **YOLOv8** riêng (`weights/best.pt`).

## Thành viên nhóm

| STT | Họ và tên |
| :---: | :--- |
| 1 | Nguyễn Đăng Khoa |
| 2 | Phạm Hùng Khổng |
| 3 | Phạm Trọng Nguyên |
| 4 | Lê Trung Nghĩa |
| 5 | Hồ Đoàn Nhựt Thắng |



## Video đầu vào (`input_match.mp4`)

Tải video trận đấu mẫu tại Google Drive và đặt vào thư mục dự án với tên **`input_match.mp4`**:

- [Tải input_match.mp4 trên Google Drive](https://drive.google.com/file/d/15hz9fopXnDSesXC7Bl0cKgY1_Wnf7jju/view?usp=sharing)

## Cấu trúc thư mục dự án

badminton_heatmap/
 run_auto.py              - CHẠY TỰ ĐỘNG 1 LỆNH: đưa video vào -> tự ra demo + heatmap (không cần train lại)
 
 config.py                - Cấu hình đường dẫn, kích thước nửa sân BWF & biên lọc trọng tài
 
 court_utils.py           - Tự động nhận diện 4 góc sân, Homography, lọc VĐV & vẽ sân 2D
 
 1_extract_frames.py      - [Training] Trích xuất khung hình từ video để tạo dataset
 
 2_auto_label.py          - [Training] Tự động gán nhãn class 'player' (chỉ trong nửa sân, lọc trọng tài)
 
 3_train_yolo.py          - [Training] Huấn luyện & đánh giá mô hình YOLOv8, xuất weights/best.pt
 
 4_process_video.py       - Quét video, quy đổi tọa độ bàn chân & lưu foot_points.csv
 
 5_plot_heatmap.py        - Tạo ảnh heatmap mượt từ foot_points.csv & in % vùng hoạt động
 
 6_make_demo.py           - Tạo riêng video demo (< 2 phút) có live heatmap trực tiếp
 
 dataset/                 - Tập dữ liệu train/val và file data.yaml
 
 dataset_raw/             - Ảnh thô trích xuất từ video
 
 weights/
 
   └── best.pt              - Trọng số mô hình AI đã huấn luyện sẵn
   
 runs/                    - Log và kết quả quá trình huấn luyện
 
 court_points.json        - Tọa độ 4 góc nửa sân tự động nhận diện được
 
 foot_points.csv          - Tọa độ bàn chân sau khi quy đổi Homography (đơn vị: mét)
 
 output_heatmap_half.png  - Ảnh heatmap nửa sân đầu ra
 
