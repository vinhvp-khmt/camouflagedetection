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
            ["📖 Thông tin dự án", "🎯 Ứng dụng AI (Demo)"]
        )
        
        st.divider()
        st.markdown(
            "<sub>Powered by YOLO26 & Streamlit<br/>© 2026 COD Research Team</sub>", 
            unsafe_allow_html=True
        )

    if menu_selection == "📖 Thông tin dự án":
        render_project_info()
    elif menu_selection == "🎯 Ứng dụng AI (Demo)":
        render_demo()


if __name__ == "__main__":
    main()
