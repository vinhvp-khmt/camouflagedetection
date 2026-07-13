# COD10K-v3 YOLO26 Training Plan

Mục tiêu: phát hiện/segment động vật ngụy trang trong môi trường sống bằng YOLO26 segmentation pretrained, có COD metrics, demo trực quan và SOTA positioning để báo cáo.

## Thứ tự chạy trên Kaggle

1. `01_stage1_yolo26_cod10k_baseline.ipynb`
   - Add dataset Kaggle: `boatshuai/cod10k-v3`.
   - Tự chuyển mask COD10K sang YOLO segmentation polygon.
   - Train từ `yolo26m-seg.pt`, fallback sang `yolo26s-seg.pt` hoặc `yolo26n-seg.pt` nếu T4 OOM.
   - Output chính: `/kaggle/working/cod10k_yolo26_stage1/best.pt` và `stage1_best.pt`.

2. `02_stage2_yolo26_cod10k_hard_mining.ipynb`
   - Add dataset COD10K-v3.
   - Add output của Stage 1 làm input notebook.
   - Copy `stage1_best.pt` và train tiếp theo hướng low-LR contextual refinement.
   - Giữ một phần ảnh background/NonCAM dưới dạng label rỗng để model học khi nào không nên phát hiện, nhưng giới hạn tỉ lệ để không làm epoch quá chậm.
   - Giảm mạnh mosaic/mixup/copy-paste để tránh phá ngữ cảnh tự nhiên của bài toán COD.
   - Hard mining được bỏ trong lần này để tránh OOM/CUDA fragmentation trên Kaggle T4.
   - Stage 2 COD eval được skip; Stage 3 mới là notebook báo cáo cuối.
   - Output chính: `/kaggle/working/cod10k_yolo26_stage2/best.pt` và `stage2_best.pt`.

3. `03_stage3_yolo26_cod10k_final_report.ipynb`
   - Add dataset COD10K-v3.
   - Add output của Stage 2 làm input notebook.
   - Copy `stage2_best.pt`; không train thêm.
   - Tạo báo cáo cuối: COD metrics, visualization, ground-truth comparison, SAHI/SAM2 ablation, robustness smoke test và SOTA positioning.
   - Output chính: `/kaggle/working/cod10k_yolo26_stage3/best.pt`, `stage3_best.pt`, `final_report.json`.
   - Output demo báo cáo: `stage3_demo_report/visual_report.html`, `stage3_demo_report/panels/*.png`, `stage3_demo_report/prediction_masks/*.png`, `stage3_demo_report/demo_manifest.csv`.
   - Output SOTA positioning: `sota_positioning_report.md`, `sota_comparison.csv`, `robustness_smoke_summary.csv`.
   - Output ablation hậu xử lý: `stage3_refinement_ablation/refinement_ablation_summary.csv`, `stage3_refinement_ablation/refinement_ablation_report.html`.

## Chiến lược chính

- Task chính là instance segmentation một class: `camouflaged_animal`.
- Stage 1 học baseline ổn định với augmentation vừa phải.
- Stage 2 context refinement từ checkpoint Stage 1: thêm negative/background empty-label có giới hạn, LR vừa phải hơn và augmentation nhẹ để giảm false positive nhưng vẫn học kịp trong 12h.
- Stage 3 là report-only: load checkpoint Stage 2, không train thêm.
- Stage 3 thêm optional ablation hậu xử lý: YOLO26 raw, SAHI-style tiling, YOLO26+SAM2, SAHI+SAM2 nếu SAM2/checkpoint có sẵn.
- SOTA được dùng để định vị kết quả, không reproduce full paper trong 12h/T4.
- Mỗi notebook có logging thời gian, ETA theo epoch, early stop khi plateau và fallback OOM.

## Timeout policy

Ưu tiên số một là không mất artifact vì Kaggle timeout. Notebook đặt cutoff nội bộ trước 12h:

- Stage 1 train dừng quanh `10.8h`, sample eval dừng trước `11.55h`.
- Stage 2 train dừng quanh `10.6h`; COD eval được skip để tránh OOM sau train và chừa buffer export trước timeout 12h.
- Stage 3 không train; COD eval có fallback nhiều mức `640 -> 512 -> 384`, visual report/ablation/robustness đều có placeholder nếu lỗi để không hỏng báo cáo cuối.
- Stage 3 refinement ablation dừng trước `11.82h`; nếu thiếu SAM2 hoặc checkpoint, notebook tự bỏ qua biến thể SAM2 và vẫn giữ YOLO/SAHI summary.

Nếu gần hết giờ, notebook sẽ export `best.pt` trước và chỉ tạo partial metrics/demo. `final_report.json` ghi `cod_eval_images` và `cod_eval_is_adaptive_partial` để báo cáo minh bạch.

## COD metrics

Notebook báo cáo:

- `MAE`
- `IoU@0.5`
- `Dice@0.5`
- `maxF`
- `meanF`
- `Smeasure`
- `Emeasure`

Stage 1 đánh giá sample để sanity check. Stage 2 skip COD eval để ưu tiên checkpoint. Stage 3 chạy evaluation/report cuối nếu còn đủ budget.

## SOTA positioning

Stage 3 tạo `sota_positioning_report.md` và `sota_comparison.csv` để đặt kết quả vào bối cảnh các hướng mạnh trong Camouflaged Object Detection:

- `CamoDiffusion`: diffusion-based COD, mốc MAE mạnh trên COD10K.
- `C3Net`: context/edge specialized COD, mốc S-measure mạnh trên COD10K.
- `CamoNAS`: hướng SOTA rất mới dùng frequency-aware NAS cho COD.
- `SINet-v2`, `PFNet`, `ZoomNet`: các baseline COD kinh điển, đồng thời là mốc robustness trong COD10K-C.

Notebook cũng chạy `robustness_smoke_summary.csv`, một stress test nhỏ theo tinh thần COD10K-C trên blur, motion blur, noise, JPEG và dark images. Đây không thay thế benchmark COD10K-C đầy đủ, nhưng đủ để báo cáo mô hình hoạt động ra sao trong điều kiện thực tế bị nhiễu.

Claim nên dùng trong báo cáo: pipeline này là SOTA-aware và resource-bounded, tối ưu cho Kaggle T4/12h, có artifact deploy được và demo được; không claim là paper-level SOTA nếu chưa reproduce cùng split/evaluation chính thức.

## SAHI + SAM2 refinement ablation

Stage 3 có ablation hậu xử lý để nối lại chuỗi đã có trong thí nghiệm cũ:

- `YOLO26`: dự đoán trực tiếp từ `best.pt`, dùng cho deploy/FPS tốt.
- `SAHI_YOLO26`: tiling kiểu SAHI để cải thiện recall với vật nhỏ hoặc bị bỏ sót.
- `YOLO26_SAM2`: dùng box/mask YOLO làm prompt cho SAM2 để refine biên.
- `SAHI_YOLO26_SAM2`: kết hợp tiling để tìm vật nhỏ và SAM2 để refine biên.

SAM2 là optional. Nếu Kaggle không có package `sam2` hoặc không có checkpoint `sam2*.pt/.pth` trong `/kaggle/input`, notebook sẽ skip SAM2 có log. Phần này không ảnh hưởng đến `best.pt`; nó chỉ phục vụ ablation và báo cáo thực tế.

## Demo trực quan ở Stage 3

Stage 3 không chỉ xuất số liệu. Sau khi train xong, notebook tạo một visual report gồm các mẫu tốt, trung bình và khó nhất theo IoU.

Mỗi panel PNG gồm:

- ảnh gốc,
- ground-truth overlay,
- prediction overlay,
- error map: TP màu xanh, FP màu đỏ, FN màu xanh dương,
- ground-truth mask,
- prediction probability mask.

File `visual_report.html` có thể mở trực tiếp trong Kaggle output hoặc tải về để đưa vào báo cáo/demo. File `demo_manifest.csv` map từng panel với ảnh gốc, ground-truth mask, prediction mask và metric tương ứng.
