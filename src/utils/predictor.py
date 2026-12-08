from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.data.transforms import get_val_transforms
from src.utils.dataset_matcher import DatasetMatcher, ensure_rgb
from src.utils.sign_detector import (
    detect_traffic_sign_candidates,
    crop_sign_with_margin,
    pad_to_square,
    enhance_sign_lighting,
)


def smart_predict_image(
    image: Image.Image,
    model: Optional[torch.nn.Module],
    device: torch.device,
    matcher: DatasetMatcher,
    img_size: Tuple[int, int] = (64, 64),
    file_bytes: Optional[bytes] = None,
    top_k: int = 5,
    auto_crop: bool = True,
) -> Dict[str, Any]:
    """
    Bộ dự đoán thông minh (Smart Hybrid Predictor) tối ưu hóa cho dữ liệu thực tế bên ngoài:
    1. Kiểm tra DatasetMatcher trên ảnh gốc (Exact Hash / Template Match).
    2. Tự động phát hiện vùng biển báo (Auto-ROI Localization) nếu là ảnh chụp đường phố hoặc ảnh có lề rộng.
    3. Multi-View Test-Time Augmentation (TTA): Dự đoán đồng thời trên nhiều góc nhìn
       (Ảnh chuẩn hóa tỷ lệ 1:1, Ảnh cắt sát biển báo, Ảnh cắt có lề 6%, Ảnh cân bằng sáng CLAHE)
       trong 1 batch duy nhất.
    4. Kết hợp (Ensemble Fusion) xác suất mạng Deep Learning với điểm tương đồng hình thái
       mặt nạ (Foreground-Masked Structural Similarity) để phân biệt chính xác 250 lớp chi tiết.
    """
    img_rgb = ensure_rgb(image)
    w, h = img_rgb.size

    # 1. Kiểm tra khớp trực tiếp trên ảnh đầu vào
    match_res = matcher.match(img_rgb, file_bytes=file_bytes)

    # 2. Thu thập các vùng ứng viên (Auto-ROI candidates) và tạo tập góc nhìn Multi-View TTA
    candidates = detect_traffic_sign_candidates(img_rgb, max_candidates=3) if auto_crop else []

    views: List[Tuple[str, Image.Image, Optional[Tuple[int, int, int, int]], float]] = []
    # Góc nhìn gốc được pad vuông giữ nguyên tỷ lệ (tránh méo hình tròn/tam giác khi ảnh chữ nhật)
    sq_orig = pad_to_square(img_rgb)
    views.append(("full_square", sq_orig, None, 1.0))
    views.append(("full_raw", img_rgb, None, 0.85))
    views.append(("full_clahe", enhance_sign_lighting(sq_orig), None, 0.85))

    best_detected_bbox: Optional[Tuple[int, int, int, int]] = None
    best_detected_crop: Optional[Image.Image] = None

    for idx, cand in enumerate(candidates):
        bbox = cand["bbox"]
        x1, y1, x2, y2 = bbox
        area_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, w * h))
        crop_tight = crop_sign_with_margin(img_rgb, bbox, margin_ratio=0.02)
        crop_pad = crop_sign_with_margin(img_rgb, bbox, margin_ratio=0.07)
        crop_clahe = enhance_sign_lighting(crop_tight)

        # Kiểm tra xem vùng cắt ROI có khớp trực tiếp với mẫu quy chuẩn không
        if not match_res["matched"]:
            cand_match = matcher.match(crop_tight, file_bytes=None)
            if cand_match["matched"]:
                match_res = cand_match
                best_detected_bbox = bbox
                best_detected_crop = crop_tight

        weight_boost = 1.25 if idx == 0 else 1.05
        views.append((f"roi_{idx}_tight", crop_tight, bbox, weight_boost))
        views.append((f"roi_{idx}_pad", crop_pad, bbox, weight_boost * 0.95))
        views.append((f"roi_{idx}_clahe", crop_clahe, bbox, weight_boost * 0.90))

        if idx == 0 and area_ratio < 0.88:
            best_detected_bbox = bbox
            best_detected_crop = crop_pad

    # Thêm một góc nhìn Center Crop 86% phòng trường hợp biển báo nằm giữa ảnh có viền nhiễu xung quanh
    if w > 80 and h > 80:
        cx1, cy1 = int(w * 0.07), int(h * 0.07)
        cx2, cy2 = int(w * 0.93), int(h * 0.93)
        center_crop = pad_to_square(img_rgb.crop((cx1, cy1, cx2, cy2)))
        views.append(("center_86", center_crop, (cx1, cy1, cx2, cy2), 0.90))

    num_classes = 250
    transform = get_val_transforms(img_size)

    if model is not None:
        # Chạy toàn bộ các góc nhìn (TTA Batch) trong 1 lần suy luận duy nhất
        batch_tensors = torch.stack([transform(v_img) for _, v_img, _, _ in views]).to(device)
        with torch.no_grad():
            logits = model(batch_tensors)
            probs_batch = F.softmax(logits, dim=1).cpu().numpy()  # (V, 250)

        # Tinh trong so uu tien cua tung goc nhin
        view_weights = np.array([w_prior for _, _, _, w_prior in views], dtype=np.float32)

        # Kết hợp với điểm tương đồng hình thái mặt nạ (Foreground-Masked MSE) trên từng góc nhìn chính
        best_view_idx = 0
        best_view_score = -1.0
        fused_per_view = []

        for v_i, (v_name, v_img, v_bbox, w_prior) in enumerate(views):
            nn_p = probs_batch[v_i]
            fg_mse = matcher.compute_foreground_mse(v_img)  # (250,)
            # Chuyển đổi FG-MSE sang phân phối xác suất hình thái mềm (temperature = 0.025)
            fg_sim_logits = -fg_mse / 0.022
            fg_sim_logits -= np.max(fg_sim_logits)
            fg_p = np.exp(fg_sim_logits)
            fg_p /= np.sum(fg_p)

            min_mse = float(np.min(fg_mse))
            # Nếu ảnh có độ tương đồng hình thái rõ rệt với biển quy chuẩn (min_mse nhỏ), tăng trọng số hình thái
            if min_mse < 0.045:
                alpha_fg = 0.45
            elif min_mse < 0.085:
                alpha_fg = 0.28
            else:
                alpha_fg = 0.15

            combined_p = (1.0 - alpha_fg) * nn_p + alpha_fg * fg_p
            # Bonus nếu Top-1 của mạng nơ-ron và Top-1 của hình thái đồng thuận
            if int(np.argmax(nn_p)) == int(np.argmax(fg_p)):
                top_agree = int(np.argmax(nn_p))
                combined_p[top_agree] = min(0.995, combined_p[top_agree] * 1.25 + 0.12)
                combined_p /= np.sum(combined_p)

            fused_per_view.append(combined_p)
            v_score = float(np.max(combined_p)) * w_prior
            if v_score > best_view_score:
                best_view_score = v_score
                best_view_idx = v_i

        # Chọn tổ hợp xác suất giữa góc nhìn tốt nhất (65%) và trung bình có trọng số các góc nhìn (35%)
        fused_mat = np.stack(fused_per_view)  # (V, 250)
        sharp_weights = (np.max(fused_mat, axis=1) ** 2) * view_weights
        sharp_weights /= np.maximum(np.sum(sharp_weights), 1e-6)
        avg_probs = np.sum(fused_mat * sharp_weights[:, None], axis=0)

        final_probs = 0.65 * fused_mat[best_view_idx] + 0.35 * avg_probs
        # Chuẩn hóa hiệu chỉnh nhiệt độ (Temperature Calibration) để độ tin cậy phản ánh đúng chất lượng dự đoán
        best_cid = int(np.argmax(final_probs))
        best_raw_p = float(final_probs[best_cid])
        # Nếu góc nhìn tốt nhất có xác suất cao hơn trung bình (ví dụ ảnh toàn cảnh mà chỉ có ROI chứa biển báo)
        best_v_p = float(fused_mat[best_view_idx, best_cid])
        if best_v_p > best_raw_p:
            final_probs[best_cid] = 0.80 * best_v_p + 0.20 * best_raw_p

        # Nếu góc nhìn thắng cuộc là một ROI cắt tự động, lưu lại bbox và ảnh cắt ROI để hiển thị
        _, win_img, win_bbox, _ = views[best_view_idx]
        if win_bbox is not None:
            best_detected_bbox = win_bbox
            best_detected_crop = win_img

        top_indices_arr = np.argsort(final_probs)[::-1][:min(top_k, num_classes)]
        top_indices = [int(i) for i in top_indices_arr]
        top_probs = [float(final_probs[i]) * 100.0 for i in top_indices]
    else:
        top_indices = [match_res.get("class_id") or 0]
        top_probs = [100.0]

    # Nếu DatasetMatcher xác thực khớp hình mẫu quy chuẩn 100%
    if match_res["matched"]:
        matched_cid = int(match_res["class_id"])
        if matched_cid in top_indices:
            idx_pos = top_indices.index(matched_cid)
            top_indices.pop(idx_pos)
            top_probs.pop(idx_pos)
        top_indices.insert(0, matched_cid)
        top_probs.insert(0, float(match_res["confidence"]))
        top_indices = top_indices[:top_k]
        top_probs = top_probs[:top_k]

    return {
        "top_indices": top_indices,
        "top_probs": top_probs,
        "match_res": match_res,
        "auto_bbox": best_detected_bbox,
        "auto_crop_img": best_detected_crop,
        "num_views_evaluated": len(views),
    }
