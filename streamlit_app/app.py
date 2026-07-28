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


st.set_page_config(page_title="Camouflaged Animal Segmentation", layout="wide")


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
    cols = st.columns(4)
    cols[0].metric("Detections", metadata.get("detections", 0))
    best_conf = metadata.get("best_confidence")
    cols[1].metric("Best confidence", f"{best_conf:.3f}" if best_conf is not None else "-")
    cols[2].metric("Elapsed", f"{metadata.get('elapsed_seconds', 0):.2f}s")
    cols[3].metric("Image size", metadata.get("imgsz", "-"))


def render_output(path: Path, media_type: str) -> None:
    if media_type == "image":
        st.image(str(path), caption=path.name, use_container_width=True)
    elif media_type == "video":
        st.video(str(path))


def render_download(path: Path, key: str | None = None) -> None:
    mime = "video/mp4" if path.suffix.lower() == ".mp4" else "image/png"
    st.download_button(
        "Download output",
        data=path.read_bytes(),
        file_name=path.name,
        mime=mime,
        use_container_width=True,
        key=key,
    )


def render_intro():
    st.title("Giới thiệu đề tài")
    st.markdown("""
    ### TỐI ƯU HÓA BÀI TOÁN PHÁT HIỆN ĐỐI TƯỢNG NGỤY TRANG TRONG MÔI TRƯỜNG TỰ NHIÊN VỚI YOLO26

    **Học phần:** Thị giác máy tính và ứng dụng  
    **Giảng viên giảng dạy:** PGS.TS. Hoàng Văn Dũng

    **Học viên thực hiện:**
    - Bùi Nguyên Nghĩa (KHMT836021)
    - Võ Phú Vinh (KHMT836036)

    #### Bối cảnh nghiên cứu
    Phát hiện đối tượng ngụy trang (Camouflaged Object Detection – COD) là bài toán nhận diện và phân đoạn các đối tượng có ngoại hình hòa lẫn gần như hoàn toàn vào nền xung quanh (ví dụ: tắc kè trên thân cây, cá bơn trên nền cát). Đề tài này nhằm xây dựng một pipeline phát hiện và phân đoạn đối tượng ngụy trang sử dụng họ mô hình YOLO26-seg tối ưu hóa cho môi trường tài nguyên hạn chế.
    """)


def render_dataset():
    st.title("Bộ dữ liệu COD10K-v3")
    st.markdown("""
    Đề tài sử dụng bộ dữ liệu **COD10K-v3**, một trong những bộ dữ liệu chuẩn mực lớn nhất cho bài toán phát hiện đối tượng ngụy trang.

    #### Thống kê bộ dữ liệu
    - **Tổng số ảnh:** 10.000 ảnh (chia thành 6.000 ảnh huấn luyện và 4.000 ảnh kiểm tra).
    - **Ảnh có đối tượng ngụy trang (CAM):** 5.066 ảnh, thuộc 5 siêu lớp: Aquatic, Terrestrial, Flying, Amphibian, Other.
    - **Ảnh nền/nhiễu (NonCAM):** 4.935 ảnh, không chứa đối tượng ngụy trang.

    #### Tiền xử lý
    - Nhãn gốc của bộ dữ liệu là các mặt nạ nhị phân mức điểm ảnh (pixel-level mask).
    - Để phù hợp với mô hình YOLO26-seg, toàn bộ mặt nạ đã được tự động tiền xử lý chuyển sang định dạng đa giác YOLO (YOLO polygon format). Các ảnh rỗng (NonCAM) được loại khỏi quá trình huấn luyện nhằm tối ưu ngân sách tính toán.
    """)


def render_model():
    st.title("Giải thích mô hình")
    st.markdown("""
    #### Phương pháp tiếp cận
    Đề tài sử dụng mô hình **YOLO26m-seg**, nổi bật về tốc độ suy luận thời gian thực và kiến trúc không dùng NMS. Tuy nhiên, để vượt qua giới hạn tài nguyên tính toán (Kaggle T4 GPU giới hạn 12h/phiên), nhóm đã áp dụng chiến lược **huấn luyện 4 giai đoạn nâng dần độ phân giải** (640 -> 768 -> 896 -> 1024).

    #### Hậu xử lý (Post-processing)
    Để khắc phục đặc thù biên kém mịn của các mạng YOLO-seg, đề tài kết hợp các kỹ thuật hậu xử lý:
    - **SAM2 (Segment Anything Model 2):** Dùng hộp bao của YOLO26 làm prompt cho SAM2 để tinh chỉnh và tạo ra mặt nạ sắc nét hơn.
    - **SAHI (Slicing Aided Hyper Inference):** Hỗ trợ phát hiện các vật thể quá nhỏ bằng cách suy luận trên các lát cắt của ảnh.

    #### Kết quả thực nghiệm
    - Cấu hình **S4_1024 + SAM2** đạt điểm số COD tốt nhất (COD_score = 2.304), vượt qua các phương pháp tiêu chuẩn cũ như SINet (2020) và tiệm cận các mô hình SOTA chuyên biệt.
    - Đổi lại, tốc độ suy luận giảm xuống còn 1.36 FPS. Nếu sử dụng YOLO26 thuần (không có SAM2), hệ thống đạt tốc độ thời gian thực (12-15 FPS) với chất lượng biên ở mức khá.
    """)


def render_demo():
    st.title("Mô phỏng ứng dụng")
    st.caption("Tải lên một hình ảnh hoặc video, chạy mô hình phân đoạn YOLO26 đã được huấn luyện, và lưu trữ kết quả trong lịch sử phiên làm việc.")
    
    tabs = st.tabs(["Process", "History"])

    with tabs[0]:
        uploaded = st.file_uploader(
            "Upload image or video",
            type=sorted([ext.lstrip(".") for ext in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS]),
        )

        if uploaded is None:
            st.info("Upload an image or video to start.")
        else:
            media_type = file_kind(uploaded.name)
            if media_type is None:
                st.error("Unsupported file type.")
                st.stop()

            left, right = st.columns([1, 1], gap="large")
            with left:
                st.subheader("Input")
                if media_type == "image":
                    st.image(uploaded, use_container_width=True)
                else:
                    st.video(uploaded)

            with right:
                st.subheader("Output")
                run = st.button("Process", type="primary", use_container_width=True)

                if run:
                    try:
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

                        render_output(output_path, media_type)
                        render_metrics(metadata)
                        render_download(output_path, key="download_process")
                        st.success("Saved to history.")
                    except Exception as exc:
                        st.error(f"Processing failed: {type(exc).__name__}: {exc}")

    with tabs[1]:
        st.subheader("History")
        history = list_history()
        if not history:
            st.info("No processed files yet.")
        else:
            for item in history:
                label = f"{item.created_at} | {item.media_type} | {item.input_name}"
                with st.expander(label, expanded=False):
                    render_output(item.output_path, item.media_type)
                    render_metrics(item.metadata)
                    render_download(item.output_path, key=f"download_history_{item.run_id}")


def main():
    inject_css()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    
    with st.sidebar:
        st.subheader("Điều hướng")
        menu_selection = st.radio(
            "Chọn chức năng:",
            ["Giới thiệu đề tài", "Bộ dữ liệu", "Giải thích mô hình", "Mô phỏng ứng dụng"]
        )
        
        st.divider()
        
        if menu_selection == "Mô phỏng ứng dụng":
            st.subheader("Model")
            st.text_input("Model URL", value=MODEL_URL, disabled=True)
            st.caption(f"Cache path: `{MODEL_PATH}`")
        
            st.subheader("Inference")
            st.session_state.imgsz = st.select_slider("Image size", options=[512, 640, 704, 768, 896], value=DEFAULT_IMGSZ)
            st.session_state.conf = st.slider("Confidence", 0.01, 0.90, DEFAULT_CONF, 0.01)
            st.session_state.iou = st.slider("IoU", 0.10, 0.95, DEFAULT_IOU, 0.01)
            device_choice = st.selectbox("Device", ["auto", "cpu", "0"], index=0)
            st.session_state.device = None if device_choice == "auto" else device_choice
        
            with st.expander("Video limits", expanded=False):
                st.session_state.frame_stride = st.slider("Frame stride", 1, 10, 2)
                st.session_state.max_seconds = st.slider("Max seconds", 3, 120, 30)

    if menu_selection == "Giới thiệu đề tài":
        render_intro()
    elif menu_selection == "Bộ dữ liệu":
        render_dataset()
    elif menu_selection == "Giải thích mô hình":
        render_model()
    elif menu_selection == "Mô phỏng ứng dụng":
        render_demo()


if __name__ == "__main__":
    main()
