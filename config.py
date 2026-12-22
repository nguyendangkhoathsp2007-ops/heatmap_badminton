import os
import numpy as np

# Thu muc goc cua du an
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Duong dan du lieu & ket qua
VIDEO_PATH = os.path.join(BASE_DIR, "input_match.mp4")
DATASET_RAW_DIR = os.path.join(BASE_DIR, "dataset_raw", "images")
DATA_YAML = os.path.join(BASE_DIR, "dataset", "data.yaml")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
MODEL_WEIGHTS = os.path.join(WEIGHTS_DIR, "best.pt")

CORNERS_JSON = os.path.join(BASE_DIR, "court_points.json")
CSV_OUTPUT = os.path.join(BASE_DIR, "foot_points.csv")
HEATMAP_OUT = os.path.join(BASE_DIR, "output_heatmap_half.png")
DEMO_VIDEO_OUT = os.path.join(BASE_DIR, "demo_output.mp4")

# Tham so trich xuat anh
EXTRACT_INTERVAL_SEC = 1.5

# Tham so huan luyen YOLOv8
TRAIN_EPOCHS = 40
TRAIN_IMGSZ = 640
TRAIN_BATCH = 16
TRAIN_DEVICE = "cpu"       # "cpu" neu khong co GPU, doi thanh 0 neu co GPU NVIDIA
TRAIN_FROM_SCRATCH = False # True neu giang vien bat buoc train hoan toan tu dau

# Tham so suy luan & LOC TRONG TAI / NGUOI NGOAI SAN
CONF_THRESHOLD = 0.40
FRAME_STRIDE = 3           # Quet 1 frame moi 3 frame (nhanh gap ~3 lan)
MAX_PLAYERS = 2            # 2 neu danh doi, doi thanh 1 neu danh don
DEMO_DURATION_SEC = 45     # Do dai video demo (< 2 phut)

# Bien loc chat che quanh NUA SAN (met) de KHONG quet trong tai / giam bien
MARGIN_SIDE_M = 0.20       # Bien doc trai/phai (20 cm -> loai trong tai & ghe trong tai)
MARGIN_NET_M = 0.05        # Bien sat luoi (5 cm -> khong quet VDV ben kia luoi)
MARGIN_BACK_M = 0.35       # Bien sau vach cuoi san (35 cm -> cho phep lui cuu cau)

# Kich thuoc chuan NUA SAN cau long BWF (don vi: met)
COURT_W = 6.10             # Chieu rong danh doi
HALF_L = 6.70              # Chieu dai 1 nua san (tu luoi den vach cuoi san)
SINGLE_MARGIN = 0.46       # Le doc danh don: (6.10 - 5.18) / 2
SHORT_SERVICE_DIST = 1.98  # Tu luoi den vach giao cau ngan
LONG_SERVICE_BACK = 0.76   # Tu bien cuoi san vao vach giao cau dai (danh doi)

# Toa do 4 goc ngoai cua NUA SAN GAN (nhin tu phia sau san):
# [0] Luoi-Trai -> [1] Luoi-Phai -> [2] CuoiSan-Phai -> [3] CuoiSan-Trai
DST_POINTS = np.array([
    [0.0,     0.0],        # 1: Giao diem mep luoi va bien trai
    [COURT_W, 0.0],        # 2: Giao diem mep luoi va bien phai
    [COURT_W, HALF_L],     # 3: Goc cuoi san ben phai (gan camera)
    [0.0,     HALF_L],     # 4: Goc cuoi san ben trai (gan camera)
], dtype=np.float32)
