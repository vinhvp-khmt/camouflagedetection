from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from config import (
    DEFAULT_CONF,
    DEFAULT_IMGSZ,
    DEFAULT_IOU,
    HISTORY_DIR,
    IMAGE_EXTENSIONS,
    MODEL_PATH,
    MODEL_URL,
    OUTPUT_DIR,
    VIDEO_EXTENSIONS,
)
from inference import predict_image, predict_video
from model_utils import ensure_model_file, load_yolo_model
from storage import create_history_dir, list_history, prune_history, save_metadata, save_upload


st.set_page_config(page_title="Camouflaged Animal Segmentation", layout="wide", page_icon="🦎")


TRAINING_STAGES = [
    {
        "Giai đoạn": "GĐ1",
        "Checkpoint": "S1_640",
        "Image size": 640,
        "Epoch": 90,
        "Train giờ": 6.36,
        "Phút/epoch": 3.4,
        "VRAM đỉnh (GB)": 7.3,
        "Mask fitness": 0.1460,
        "COD score @1024": 2.057,
    },
    {
        "Giai đoạn": "GĐ2",
        "Checkpoint": "S2_768",
        "Image size": 768,
        "Epoch": 75,
        "Train giờ": 7.51,
        "Phút/epoch": 4.9,
        "VRAM đỉnh (GB)": 7.0,
        "Mask fitness": 0.1580,
        "COD score @1024": 2.099,
    },
    {
        "Giai đoạn": "GĐ3",
        "Checkpoint": "S3_896",
        "Image size": 896,
        "Epoch": 50,
        "Train giờ": 6.18,
        "Phút/epoch": 6.1,
        "VRAM đỉnh (GB)": 11.3,
        "Mask fitness": 0.1629,
        "COD score @1024": 2.211,
    },
    {
        "Giai đoạn": "GĐ4",
        "Checkpoint": "S4_1024",
        "Image size": 1024,
        "Epoch": 25,
        "Train giờ": 4.22,
        "Phút/epoch": 8.4,
        "VRAM đỉnh (GB)": 13.5,
        "Mask fitness": 0.1588,
        "COD score @1024": 2.267,
    },
]

FAIR_EVAL_RESULTS = [
    {"Model": "S1_640", "Sα": 0.743, "Eφ": 0.778, "Fβω": 0.585, "MAE": 0.050, "Mask mAP@50": 0.151, "Mask mAP@50-95": 0.074, "COD score": 2.057, "FPS": 11.8},
    {"Model": "S2_768", "Sα": 0.756, "Eφ": 0.781, "Fβω": 0.606, "MAE": 0.044, "Mask mAP@50": 0.162, "Mask mAP@50-95": 0.082, "COD score": 2.099, "FPS": 12.1},
    {"Model": "S3_896", "Sα": 0.781, "Eφ": 0.818, "Fβω": 0.651, "MAE": 0.039, "Mask mAP@50": 0.171, "Mask mAP@50-95": 0.089, "COD score": 2.211, "FPS": 12.1},
    {"Model": "S4_1024", "Sα": 0.794, "Eφ": 0.836, "Fβω": 0.673, "MAE": 0.036, "Mask mAP@50": 0.174, "Mask mAP@50-95": 0.090, "COD score": 2.267, "FPS": 12.1},
]

ABLATION_RESULTS = [
    {"Model": "S4_1024", "Tầng": "YOLO", "Sα": 0.794, "Eφ": 0.836, "Fβω": 0.673, "MAE": 0.036, "FPS": 15.40, "COD score": 2.267},
    {"Model": "S4_1024", "Tầng": "+SAM2", "Sα": 0.805, "Eφ": 0.841, "Fβω": 0.694, "MAE": 0.036, "FPS": 1.36, "COD score": 2.304},
    {"Model": "S4_1024", "Tầng": "+SAHI+SAM2", "Sα": 0.742, "Eφ": 0.814, "Fβω": 0.581, "MAE": 0.055, "FPS": 0.71, "COD score": 2.082},
    {"Model": "S3_896", "Tầng": "YOLO", "Sα": 0.781, "Eφ": 0.818, "Fβω": 0.651, "MAE": 0.039, "FPS": 15.48, "COD score": 2.211},
    {"Model": "S3_896", "Tầng": "+SAM2", "Sα": 0.790, "Eφ": 0.822, "Fβω": 0.669, "MAE": 0.039, "FPS": 1.39, "COD score": 2.242},
    {"Model": "S3_896", "Tầng": "+SAHI+SAM2", "Sα": 0.741, "Eφ": 0.811, "Fβω": 0.583, "MAE": 0.053, "FPS": 0.71, "COD score": 2.082},
]

SOTA_COMPARISON = [
    {"Phương pháp": "SINet (2020)", "Sα": 0.776, "Eφ": 0.864, "Fβω": 0.631, "MAE": 0.043},
    {"Phương pháp": "SINet-v2 (2022)", "Sα": 0.815, "Eφ": 0.887, "Fβω": 0.680, "MAE": 0.037},
    {"Phương pháp": "BGNet (2022)", "Sα": 0.831, "Eφ": 0.901, "Fβω": 0.722, "MAE": 0.033},
    {"Phương pháp": "ZoomNet (2022)", "Sα": 0.838, "Eφ": 0.888, "Fβω": 0.729, "MAE": 0.029},
    {"Phương pháp": "FEDER (2023)", "Sα": 0.844, "Eφ": 0.911, "Fβω": 0.748, "MAE": 0.029},
    {"Phương pháp": "SAM-COD (2024-25)", "Sα": 0.883, "Eφ": 0.936, "Fβω": 0.803, "MAE": 0.024},
    {"Phương pháp": "S4_1024 + SAM2", "Sα": 0.805, "Eφ": 0.841, "Fβω": 0.694, "MAE": 0.036},
]

TRAINING_PLAN = [
    {
        "Stage": "Stage 1 - Baseline",
        "Notebook": "01_stage1_yolo26_cod10k_baseline.ipynb",
        "Đầu vào": "COD10K-v3 + YOLO26m-seg pretrained",
        "Cấu hình chính": "imgsz=640, 90 epoch, augmentation vừa phải",
        "Đầu ra": "stage1_best.pt / best.pt",
        "Vai trò": "Tạo baseline ổn định và chuyển mask COD10K sang YOLO polygon.",
    },
    {
        "Stage": "Stage 2 - Continued fine-tuning",
        "Notebook": "02_stage2_yolo26_cod10k_hard_mining.ipynb",
        "Đầu vào": "stage1_best.pt",
        "Cấu hình chính": "imgsz=768, 75 epoch, train tiếp từ Stage 1",
        "Đầu ra": "stage2_best.pt",
        "Vai trò": "Tăng recall và chất lượng mask khi độ phân giải cao hơn.",
    },
    {
        "Stage": "Stage 3 - Stable 896",
        "Notebook": "03_stage3_yolo26_cod10k_896_finetune.ipynb",
        "Đầu vào": "stage2_best.pt",
        "Cấu hình chính": "imgsz=896, 50 epoch, learning rate thấp",
        "Đầu ra": "stage3_best.pt",
        "Vai trò": "Fine-tune ổn định, đạt fitness nội bộ cao nhất.",
    },
    {
        "Stage": "Stage 4 - Final 1024",
        "Notebook": "Notebook final đa model + SAHI + SAM2",
        "Đầu vào": "stage2/stage3/stage4 checkpoints",
        "Cấu hình chính": "imgsz=1024, đánh giá công bằng, TOP-2, ablation YOLO/SAM2/SAHI",
        "Đầu ra": "final_report.json, stageA/stageB CSV, masks, demo figures",
        "Vai trò": "Chốt model S4_1024 + SAM2 và phân tích trade-off chất lượng/tốc độ.",
    },
]


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            max-width: 1180px;
            padding-top: 1.5rem;
        }
        .metric-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
        }
        .small-muted {
            color: #667085;
            font-size: 0.9rem;
        }
        .hero-title {
            text-align: center;
            font-size: 2.5rem;
            font-weight: bold;
            margin-bottom: 0;
            color: #1f77b4;
        }
        .hero-subtitle {
            text-align: center;
            font-size: 1.2rem;
            color: #666;
            margin-bottom: 2rem;
        }
        .team-table {
            margin: 0 auto;
        }
        .stage-card {
            border-left: 4px solid #1f77b4;
            padding: 0.75rem 1rem;
            margin: 0.75rem 0;
            background: #f8fafc;
        }
        .stage-card strong {
            color: #1f2937;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def file_kind(filename: str) -> str | None:
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return None


def render_metrics(metadata: dict) -> None:
    st.markdown("### 📊 Thông số xử lý (KPI Dashboard)")
    cols = st.columns(4)
    cols[0].metric("🔍 Tổng số vật thể", metadata.get("detections", 0))
    best_conf = metadata.get("best_confidence")
    cols[1].metric("⭐ Độ tin cậy cao nhất", f"{best_conf:.3f}" if best_conf is not None else "-")
    cols[2].metric("⏱️ Thời gian xử lý", f"{metadata.get('elapsed_seconds', 0):.2f}s")
    cols[3].metric("📏 Kích thước ảnh", metadata.get("imgsz", "-"))


def render_output(path: Path, media_type: str) -> None:
    if not path.exists():
        st.warning(f"File không tồn tại: {path.name}")
        return
        
    if media_type == "image":
        st.image(str(path), caption=path.name, use_container_width=True)
    elif media_type == "video":
        st.video(str(path))


def render_download(path: Path, key: str | None = None) -> None:
    if not path.exists():
        return
    mime = "video/mp4" if path.suffix.lower() == ".mp4" else "image/png"
    st.download_button(
        "⬇️ Tải kết quả",
        data=path.read_bytes(),
        file_name=path.name,
        mime=mime,
        use_container_width=True,
        key=key,
    )


def render_project_info():
    st.markdown('<div class="hero-title">🦎 Camouflage Object Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Tối ưu hóa bài toán phát hiện đối tượng ngụy trang trong môi trường tự nhiên với YOLO26</div>', unsafe_allow_html=True)

    st.markdown("""
    <div align="center">
    
    [![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
    [![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
    [![YOLO26](https://img.shields.io/badge/YOLO-26-0078D4?style=flat-square)](https://docs.ultralytics.com/)
    [![SAM2](https://img.shields.io/badge/Segment%20Anything-2-2E8B57?style=flat-square)](https://github.com/facebookresearch/segment-anything-2)
    
    ---
    
    > **Học phần:** Thị giác máy tính và ứng dụng  
    > **Chương trình:** Cao học Khoa học Máy tính — Định hướng Nghiên cứu — K36  
    > **Trường:** Đại học Sư phạm TP. Hồ Chí Minh (HCMUE)  
    
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    ## 👥 Thông tin nhóm
    
    <div align="center">
    
    | Vai trò | Họ và tên | MSHV |
    |---------|-----------|------|
    | 🧑‍💻 Thành viên | *Bùi Nguyên Nghĩa* | *KHMT836021* |
    | 🧑‍💻 Thành viên | *Võ Phú Vinh* | *KHMT836036* |
    | 👨‍🏫 Giảng viên hướng dẫn | *PGS.TS. Hoàng Văn Dũng* | — |
    
    </div>
    
    ---
    """, unsafe_allow_html=True)

    tabs = st.tabs(["🎯 Giới thiệu", "🗂️ Bộ dữ liệu COD10K", "🧠 Kiến trúc YOLO26 & SAM2"])

    with tabs[0]:
        st.markdown("""
        ### 🎯 Bối cảnh nghiên cứu
        
        Phát hiện đối tượng ngụy trang (Camouflaged Object Detection – COD) là bài toán nhận diện và phân đoạn các đối tượng có ngoại hình hòa lẫn gần như hoàn toàn vào nền xung quanh (ví dụ: tắc kè trên thân cây, cá bơn trên nền cát).
        
        Khác với bài toán phát hiện đối tượng thông thường, ở COD, ranh giới giữa tiền cảnh và hậu cảnh cực kỳ mờ nhạt về màu sắc, kết cấu lẫn hình dạng, khiến cả con người lẫn AI đều dễ bỏ sót.
        
        Đề tài này nhằm xây dựng một **pipeline phát hiện và phân đoạn đối tượng ngụy trang** sử dụng họ mô hình YOLO26-seg, được thiết kế chuyên biệt để tối ưu hóa hiệu suất trong môi trường tài nguyên hạn chế.
        """)

    with tabs[1]:
        st.markdown("""
        ### 🗂️ Bộ dữ liệu COD10K-v3
        
        Đề tài sử dụng bộ dữ liệu **COD10K-v3**, một trong những bộ dữ liệu chuẩn mực lớn nhất cho bài toán phát hiện đối tượng ngụy trang.

        #### 📊 Thống kê bộ dữ liệu
        - **Tổng số ảnh:** 10.000 ảnh (chia thành 6.000 ảnh huấn luyện và 4.000 ảnh kiểm tra).
        - **Ảnh có đối tượng (CAM):** 5.066 ảnh, thuộc 5 siêu lớp: Aquatic, Terrestrial, Flying, Amphibian, Other.
        - **Ảnh nền/nhiễu (NonCAM):** 4.935 ảnh, không chứa đối tượng ngụy trang.

        #### ⚙️ Tiền xử lý
        - Nhãn gốc của bộ dữ liệu là các mặt nạ nhị phân mức điểm ảnh (pixel-level mask).
        - Để phù hợp với mô hình YOLO26-seg, toàn bộ mặt nạ đã được tự động tiền xử lý chuyển sang định dạng đa giác YOLO (YOLO polygon format). Các ảnh rỗng (NonCAM) được loại khỏi quá trình huấn luyện nhằm tối ưu ngân sách tính toán.
        """)

    with tabs[2]:
        st.markdown("""
        ### 🧠 Kiến trúc mô hình và Phương pháp tiếp cận
        
        #### 1. Phương pháp tiếp cận
        Đề tài sử dụng mô hình **YOLO26m-seg**, nổi bật về tốc độ suy luận thời gian thực và kiến trúc không dùng NMS. Tuy nhiên, để vượt qua giới hạn tài nguyên tính toán (Kaggle T4 GPU giới hạn 12h/phiên), nhóm đã áp dụng chiến lược **huấn luyện 4 giai đoạn nâng dần độ phân giải** (640 -> 768 -> 896 -> 1024).

        #### 2. Hậu xử lý (Post-processing)
        Để khắc phục đặc thù biên kém mịn của các mạng YOLO-seg, đề tài kết hợp các kỹ thuật hậu xử lý:
        - **SAM2 (Segment Anything Model 2):** Dùng hộp bao của YOLO26 làm prompt cho SAM2 để tinh chỉnh và tạo ra mặt nạ sắc nét hơn.
        - **SAHI (Slicing Aided Hyper Inference):** Hỗ trợ phát hiện các vật thể quá nhỏ bằng cách suy luận trên các lát cắt của ảnh.

        #### 3. Kết quả thực nghiệm
        - Cấu hình **S4_1024 + SAM2** đạt điểm số COD tốt nhất (COD_score = 2.304), vượt qua các phương pháp tiêu chuẩn cũ như SINet (2020) và tiệm cận các mô hình SOTA chuyên biệt.
        - Đổi lại, tốc độ suy luận giảm xuống còn 1.36 FPS. Nếu sử dụng YOLO26 thuần (không có SAM2), hệ thống đạt tốc độ thời gian thực (12-15 FPS) với chất lượng biên ở mức khá.
        """)


def render_analysis_results() -> None:
    st.markdown("## 📈 Kết quả phân tích")
    st.caption("Tổng hợp từ báo cáo cuối và notebook đánh giá đa model YOLO26 + SAHI + SAM2 trên COD10K-v3.")

    best_config = ABLATION_RESULTS[1]
    yolo_config = ABLATION_RESULTS[0]
    cols = st.columns(4)
    cols[0].metric("Cấu hình chốt", f"{best_config['Model']} {best_config['Tầng']}")
    cols[1].metric("COD score tốt nhất", f"{best_config['COD score']:.3f}", "+0.037 so với YOLO thuần")
    cols[2].metric("Fβω sau SAM2", f"{best_config['Fβω']:.3f}", "+0.021")
    cols[3].metric("YOLO thuần", f"{yolo_config['FPS']:.1f} FPS", "phù hợp realtime")

    tabs = st.tabs(["📊 Theo giai đoạn", "🧩 Ablation hậu xử lý", "🏁 So với SOTA", "📝 Nhận xét"])

    with tabs[0]:
        st.markdown("""
        ### Đánh giá công bằng bốn checkpoint
        Tất cả checkpoint được suy luận cùng điều kiện `imgsz=1024`, `conf=0.25`.
        Độ đo COD tính trên ảnh CAM, còn mAP tính trên toàn bộ tập test.
        """)
        st.dataframe(FAIR_EVAL_RESULTS, use_container_width=True, hide_index=True)
        st.success("Kết quả tăng đều theo stage: COD score từ 2.057 ở S1_640 lên 2.267 ở S4_1024.")

    with tabs[1]:
        st.markdown("""
        ### YOLO → +SAM2 → +SAHI+SAM2
        Notebook cuối chọn TOP-2 model rồi đánh giá lại từng tầng hậu xử lý.
        SAM2 cải thiện biên nhất quán, còn SAHI ở cấu hình đã thử làm tăng dương tính giả trên nền giàu kết cấu.
        """)
        st.dataframe(ABLATION_RESULTS, use_container_width=True, hide_index=True)
        st.info("Khuyến nghị triển khai: dùng S4_1024 thuần cho realtime; dùng S4_1024 + SAM2 khi cần mask biên mịn hơn.")

    with tabs[2]:
        st.markdown("""
        ### Định vị với các phương pháp COD chuyên biệt
        Bảng này dùng để định vị kết quả trong bức tranh chung; giao thức giữa các công bố có thể khác nhau ở chi tiết.
        """)
        st.dataframe(SOTA_COMPARISON, use_container_width=True, hide_index=True)
        st.write("Cấu hình `S4_1024 + SAM2` vượt SINet (2020) ở Sα, Fβω và MAE, nhưng vẫn còn khoảng cách với các mạng COD dense chuyên biệt như FEDER và SAM-COD.")

    with tabs[3]:
        st.markdown("""
        ### Kết luận phân tích
        - Độ phân giải là đòn bẩy chính: khi train tăng từ 640 lên 1024, Sα tăng 0.743 → 0.794 và MAE giảm 0.050 → 0.036.
        - SAM2 đúng vai trò tinh chỉnh biên: Fβω của S4 tăng 0.673 → 0.694, đổi lại tốc độ giảm còn khoảng 1.36 FPS.
        - SAHI chưa phù hợp ở cấu hình hiện tại vì lát cắt nền ngụy trang dễ sinh nhiều box giả, sau đó SAM2 biến box giả thành mask sắc nét.
        - Pipeline cuối là detector thời gian thực cộng refiner, có thể chọn chế độ nhanh hoặc chế độ chất lượng tùy bối cảnh.
        """)


def render_training_stages() -> None:
    st.markdown("## 🧪 Train theo từng giai đoạn")
    st.caption("Lộ trình huấn luyện progressive-resolution giúp vượt giới hạn 12 giờ/phiên của Kaggle T4.")

    total_train_hours = sum(stage["Train giờ"] for stage in TRAINING_STAGES)
    cols = st.columns(4)
    cols[0].metric("Số stage", len(TRAINING_STAGES))
    cols[1].metric("Tổng giờ train", f"{total_train_hours:.2f}h")
    cols[2].metric("Độ phân giải cuối", "1024")
    cols[3].metric("VRAM đỉnh", "13.5 GB")

    st.markdown("### Timeline huấn luyện")
    for step in TRAINING_PLAN:
        st.markdown(
            f"""
            <div class="stage-card">
                <strong>{step["Stage"]}</strong><br/>
                <span class="small-muted">Notebook: {step["Notebook"]}</span><br/>
                <b>Đầu vào:</b> {step["Đầu vào"]}<br/>
                <b>Cấu hình:</b> {step["Cấu hình chính"]}<br/>
                <b>Đầu ra:</b> {step["Đầu ra"]}<br/>
                <b>Vai trò:</b> {step["Vai trò"]}
            </div>
            """,
            unsafe_allow_html=True,
        )

    tabs = st.tabs(["📋 Tài nguyên & hội tụ", "🔁 Cách chạy lại", "✅ Lý do chọn S4"])

    with tabs[0]:
        st.dataframe(TRAINING_STAGES, use_container_width=True, hide_index=True)
        st.write("Chi phí mỗi epoch tăng theo độ phân giải, từ 3.4 phút/epoch ở 640 lên 8.4 phút/epoch ở 1024.")

    with tabs[1]:
        st.markdown("""
        ### Quy trình tái lập trên Kaggle
        1. Chạy Stage 1 để tạo `stage1_best.pt` từ COD10K-v3 và YOLO26m-seg pretrained.
        2. Add output Stage 1 vào Stage 2, train tiếp ở `imgsz=768`, xuất `stage2_best.pt`.
        3. Add output Stage 2 vào Stage 3, fine-tune ở `imgsz=896`, xuất `stage3_best.pt`.
        4. Đưa các checkpoint vào notebook cuối để đánh giá đa model, chọn TOP-2 và chạy ablation YOLO/SAM2/SAHI.
        5. Dùng `S4_1024 + SAM2` cho báo cáo chất lượng, hoặc `S4_1024` thuần cho demo realtime trong Streamlit.
        """)

    with tabs[2]:
        st.markdown("""
        ### Chốt checkpoint
        - S4_1024 thắng trong đánh giá công bằng @1024 với COD score 2.267 trước hậu xử lý.
        - Khi thêm SAM2, COD score tăng lên 2.304 và Fβω tăng thêm 2.1 điểm phần trăm.
        - Kiểm định chống thoái lui cho thấy checkpoint 1024 vẫn tốt hơn checkpoint 896 khi cả hai cùng suy luận ở 1024.
        - Đây là cấu hình cân bằng nhất cho báo cáo cuối: có số liệu COD tốt, có mask sắc nét, và vẫn giữ tùy chọn YOLO thuần cho tốc độ.
        """)


def render_demo():
    st.markdown("## 🎯 Ứng dụng AI (Demo)")
    st.caption("Trải nghiệm thực tế khả năng nhận diện ngụy trang với ảnh hoặc video của riêng bạn.")
    
    # Check if a file is currently being processed
    if "current_file" not in st.session_state:
        st.session_state.current_file = None
        
    tabs = st.tabs(["📥 Tải dữ liệu & Cấu hình", "🚀 Kết quả nhận diện", "💾 Lịch sử"])

    with tabs[0]:
        st.info("💡 **Hướng dẫn:** Vui lòng tải lên ảnh/video và điều chỉnh cấu hình nếu cần, sau đó nhấn nút **'🚀 Bắt đầu xử lý'**.")
        
        uploaded = st.file_uploader(
            "Tải lên hình ảnh hoặc video (PNG, JPG, MP4...)",
            type=sorted([ext.lstrip(".") for ext in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS]),
        )
        
        with st.expander("⚙️ Cài đặt cấu hình AI (Nâng cao)"):
            col1, col2 = st.columns(2)
            with col1:
                st.session_state.imgsz = st.select_slider("Kích thước ảnh xử lý (Image size)", options=[512, 640, 704, 768, 896, 1024], value=DEFAULT_IMGSZ)
                st.session_state.conf = st.slider("Ngưỡng tự tin (Confidence)", 0.01, 0.90, DEFAULT_CONF, 0.01)
                st.session_state.iou = st.slider("Ngưỡng đè lấp (IoU)", 0.10, 0.95, DEFAULT_IOU, 0.01)
            with col2:
                device_choice = st.selectbox("Thiết bị xử lý (Device)", ["auto", "cpu", "0"], index=0)
                st.session_state.device = None if device_choice == "auto" else device_choice
                st.markdown("**Giới hạn xử lý Video:**")
                st.session_state.frame_stride = st.slider("Bước nhảy khung hình (Frame stride)", 1, 10, 2)
                st.session_state.max_seconds = st.slider("Thời lượng tối đa (Max seconds)", 3, 120, 30)

        if uploaded is not None:
            st.session_state.current_file = uploaded
            media_type = file_kind(uploaded.name)
            if media_type is None:
                st.error("❌ Định dạng file không được hỗ trợ.")
            else:
                st.success(f"✅ Đã tải lên thành công: {uploaded.name}")
                if st.button("🚀 Bắt đầu xử lý", type="primary", use_container_width=True):
                    # Trigger processing and save to session state to show in tab 2
                    try:
                        with st.spinner("Đang tải mô hình và xử lý dữ liệu... Vui lòng đợi."):
                            model_path = ensure_model_file()
                            model = load_yolo_model(str(model_path))

                            item_dir = create_history_dir()
                            input_path = save_upload(uploaded, item_dir)
                            output_path = item_dir / ("output.png" if media_type == "image" else "output.mp4")

                            if media_type == "image":
                                stats = predict_image(
                                    model=model,
                                    input_path=input_path,
                                    output_path=output_path,
                                    imgsz=st.session_state.imgsz,
                                    conf=st.session_state.conf,
                                    iou=st.session_state.iou,
                                    device=st.session_state.device,
                                )
                            else:
                                progress = st.progress(0)
                                stats = predict_video(
                                    model=model,
                                    input_path=input_path,
                                    output_path=output_path,
                                    imgsz=st.session_state.imgsz,
                                    conf=st.session_state.conf,
                                    iou=st.session_state.iou,
                                    frame_stride=st.session_state.frame_stride,
                                    max_seconds=st.session_state.max_seconds,
                                    device=st.session_state.device,
                                    progress_callback=progress.progress,
                                )

                            metadata = {
                                **stats,
                                "created_at": datetime.now().isoformat(timespec="seconds"),
                                "media_type": media_type,
                                "input_name": uploaded.name,
                                "output_name": output_path.name,
                                "model_url": MODEL_URL,
                            }
                            save_metadata(item_dir, metadata)
                            prune_history()
                            
                            st.session_state.last_result = {
                                'input_path': input_path,
                                'output_path': output_path,
                                'media_type': media_type,
                                'metadata': metadata,
                                'run_id': item_dir.name
                            }
                        st.success("✅ Xử lý hoàn tất! Vui lòng chuyển sang tab '🚀 Kết quả nhận diện' để xem.")
                    except Exception as exc:
                        st.error(f"❌ Xử lý thất bại: {type(exc).__name__}: {exc}")

    with tabs[1]:
        if "last_result" not in st.session_state:
            st.info("Chưa có kết quả. Vui lòng tải dữ liệu và nhấn xử lý ở tab '📥 Tải dữ liệu & Cấu hình'.")
        else:
            res = st.session_state.last_result
            render_metrics(res['metadata'])
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### 🖼️ Ảnh/Video Gốc")
                render_output(res['input_path'], res['media_type'])
            with col2:
                st.markdown("### 🎯 Kết Quả Phân Đoạn")
                render_output(res['output_path'], res['media_type'])
                render_download(res['output_path'], key="download_current_result")

    with tabs[2]:
        history = list_history()
        if not history:
            st.info("Chưa có lịch sử phiên chạy nào.")
        else:
            for item in history:
                label = f"🕒 {item.created_at} | 📁 {item.media_type.upper()} | 📝 {item.input_name}"
                with st.expander(label, expanded=False):
                    render_metrics(item.metadata)
                    
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Đầu vào:**")
                        suffix = Path(item.input_name).suffix.lower()
                        input_path = item.item_dir / f"input{suffix}"
                        render_output(input_path, item.media_type)
                    with c2:
                        st.markdown("**Kết quả:**")
                        render_output(item.output_path, item.media_type)
                    
                    render_download(item.output_path, key=f"download_history_{item.run_id}")


def main():
    inject_css()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    
    with st.sidebar:
        st.markdown("## 🧭 Điều hướng")
        menu_selection = st.radio(
            "Chọn module chức năng:",
            [
                "📖 Thông tin dự án",
                "📈 Kết quả phân tích",
                "🧪 Train theo giai đoạn",
                "🎯 Ứng dụng AI (Demo)",
            ]
        )
        
        st.divider()
        st.markdown(
            "<sub>Powered by YOLO26 & Streamlit<br/>© 2026 COD Research Team</sub>", 
            unsafe_allow_html=True
        )

    if menu_selection == "📖 Thông tin dự án":
        render_project_info()
    elif menu_selection == "📈 Kết quả phân tích":
        render_analysis_results()
    elif menu_selection == "🧪 Train theo giai đoạn":
        render_training_stages()
    elif menu_selection == "🎯 Ứng dụng AI (Demo)":
        render_demo()


if __name__ == "__main__":
    main()
