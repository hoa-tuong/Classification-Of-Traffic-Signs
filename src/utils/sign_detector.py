from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np
from PIL import Image


def extract_template_mask(bgr_img: np.ndarray) -> np.ndarray:
    """
    Trích xuất mặt nạ (alpha mask 0..255) của biển báo từ ảnh template hoặc ảnh có nền đồng nhất ở góc.
    Sử dụng FLOODFILL_FIXED_RANGE để không bao giờ bị tràn qua viền khử răng cưa (anti-aliased edge) vào trong biển báo.
    """
    h, w = bgr_img.shape[:2]
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]

    c0 = bgr_img[0, 0].astype(np.int32)
    corner_diffs = [np.max(np.abs(bgr_img[cy, cx].astype(np.int32) - c0)) for cx, cy in corners]
    is_uniform_corners = (max(corner_diffs) < 25)
    is_black_corners = all(np.max(bgr_img[cy, cx]) < 30 for cx, cy in corners)
    is_white_corners = all(np.min(bgr_img[cy, cx]) > 228 for cx, cy in corners)

    ff_flags = 4 | cv2.FLOODFILL_FIXED_RANGE

    if is_black_corners or is_white_corners or is_uniform_corners:
        mid_points = [(w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)]
        mid_diffs = [np.max(np.abs(bgr_img[my, mx].astype(np.int32) - c0)) for mx, my in mid_points]
        c0_sat = int(np.max(c0)) - int(np.min(c0))

        # Nếu cả 4 góc và 4 điểm giữa cạnh đều có màu bão hòa (xanh/đỏ/vàng) giống nhau:
        # kiểm tra xem có phải biển chữ nhật tràn viền (full-bleed) không
        is_full_bleed_colored = (not (is_black_corners or is_white_corners)) and c0_sat > 35 and max(mid_diffs) < 25

        if not is_full_bleed_colored:
            for cx, cy in corners:
                if is_black_corners and np.max(bgr_img[cy, cx]) < 30:
                    cv2.floodFill(bgr_img.copy(), flood_mask, (cx, cy), 0, loDiff=(22, 22, 22), upDiff=(22, 22, 22), flags=ff_flags)
                elif is_white_corners and np.min(bgr_img[cy, cx]) > 228:
                    cv2.floodFill(bgr_img.copy(), flood_mask, (cx, cy), 0, loDiff=(14, 14, 14), upDiff=(14, 14, 14), flags=ff_flags)
                elif is_uniform_corners and c0_sat <= 45:
                    cv2.floodFill(bgr_img.copy(), flood_mask, (cx, cy), 0, loDiff=(15, 15, 15), upDiff=(15, 15, 15), flags=ff_flags)

    outer_bg = flood_mask[1:-1, 1:-1]
    sign_mask = np.where(outer_bg > 0, 0, 255).astype(np.uint8)

    # Nếu flood fill lỡ xóa > 96% ảnh (ví dụ biển nền trắng không viền trên nền trắng), dùng Canny/Gradient để lấy đúng hộp biển
    if np.count_nonzero(sign_mask) < 0.04 * (h * w):
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)
        ys, xs = np.where(edges > 0)
        if len(xs) > 15 and len(ys) > 15:
            fallback_mask = np.zeros((h, w), dtype=np.uint8)
            fallback_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 255
            return fallback_mask
        return np.full((h, w), 255, dtype=np.uint8)

    return sign_mask


def pad_to_square(image: Image.Image, pad_color: Optional[Tuple[int, int, int]] = None) -> Image.Image:
    """Đưa ảnh chữ nhật về ảnh vuông 1:1 giữ nguyên tỷ lệ khung hình (không làm méo biển báo)."""
    w, h = image.size
    if w == h:
        return image
    if pad_color is None:
        arr = np.array(image)
        border_pixels = np.concatenate([
            arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]
        ], axis=0)
        med = np.median(border_pixels, axis=0).astype(int)
        pad_color = (int(med[0]), int(med[1]), int(med[2]))

    side = max(w, h)
    canvas = Image.new("RGB", (side, side), pad_color)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def enhance_sign_lighting(image: Image.Image) -> Image.Image:
    """
    Cân bằng ánh sáng và độ tương phản cục bộ (CLAHE trên kênh L của hệ màu LAB)
    giúp ảnh chụp ngoài trời bị ngược sáng, tối, hoặc lóa sáng trở nên rõ nét.
    """
    arr = np.array(image.convert("RGB"))
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge((l_eq, a_chan, b_chan))
    rgb_eq = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb_eq)


def detect_traffic_sign_candidates(image: Image.Image, max_candidates: int = 3) -> List[Dict[str, Any]]:
    """
    Tự động phát hiện vùng chứa biển báo giao thông (Auto-ROI Detection) từ ảnh bất kỳ:
    1. Tách biên nền đồng nhất (cho ảnh tải từ web/Google có viền trắng/đen/xám).
    2. Phân đoạn màu sắc đặc trưng giao thông (Đỏ, Xanh dương, Vàng cam, Xanh lá cao tốc, Trắng viền đen)
       kết hợp phân tích hình học Contour (Solidity, Aspect Ratio, Độ tương phản nội vùng) cho ảnh chụp đường phố.
    """
    rgb = np.array(image.convert("RGB"))
    orig_h, orig_w = rgb.shape[:2]
    candidates: List[Dict[str, Any]] = []

    # --- PHƯƠNG PHÁP 1: Cắt bỏ viền nền đồng nhất (Web/Graphic images) ---
    bgr_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    fg_mask = extract_template_mask(bgr_full)
    fg_ratio = np.count_nonzero(fg_mask) / float(orig_h * orig_w)
    if 0.02 <= fg_ratio <= 0.94:
        ys, xs = np.where(fg_mask > 0)
        if len(xs) > 10 and len(ys) > 10:
            xmin, xmax = int(xs.min()), int(xs.max()) + 1
            ymin, ymax = int(ys.min()), int(ys.max()) + 1
            bw, bh = xmax - xmin, ymax - ymin
            ar = bw / float(max(bh, 1))
            if 0.35 <= ar <= 2.6 and bw >= 16 and bh >= 16:
                candidates.append({
                    "bbox": (xmin, ymin, xmax, ymax),
                    "score": 0.95,
                    "method": "border_strip",
                    "color_group": "uniform_bg"
                })

    # --- PHƯƠNG PHÁP 2: Phát hiện biển báo trên ảnh ngoại cảnh bằng HSV + LAB + Hình học ---
    max_dim = 512
    scale = 1.0
    if max(orig_w, orig_h) > max_dim:
        scale = max_dim / float(max(orig_w, orig_h))
        work_w = max(32, int(orig_w * scale))
        work_h = max(32, int(orig_h * scale))
        bgr = cv2.resize(bgr_full, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_w, work_h = orig_w, orig_h
        bgr = bgr_full.copy()

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    img_area = float(work_w * work_h)

    # 1. Mặt nạ Đỏ (Biển cấm, Biển nguy hiểm, Biển Stop)
    red_hsv1 = cv2.inRange(hsv, np.array([0, 48, 35]), np.array([13, 255, 255]))
    red_hsv2 = cv2.inRange(hsv, np.array([162, 48, 35]), np.array([180, 255, 255]))
    red_lab = cv2.inRange(lab[:, :, 1], 148, 255)
    mask_red = cv2.bitwise_or(cv2.bitwise_or(red_hsv1, red_hsv2), red_lab)

    # 2. Mặt nạ Xanh dương (Biển hiệu lệnh, Biển chỉ dẫn)
    mask_blue = cv2.inRange(hsv, np.array([94, 55, 35]), np.array([138, 255, 255]))

    # 3. Mặt nạ Vàng / Cam (Biển cảnh báo nền vàng)
    mask_yellow = cv2.inRange(hsv, np.array([14, 65, 50]), np.array([36, 255, 255]))

    # 4. Mặt nạ Trắng sáng có tương phản cao (Biển phụ S.5xx, Biển P.133/P.134/P.135 nền trắng)
    mask_white = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 35, 255]))

    color_masks = [
        ("red", mask_red),
        ("blue", mask_blue),
        ("yellow", mask_yellow),
        ("red_yellow", cv2.bitwise_or(mask_red, mask_yellow)),
        ("white", mask_white),
        ("blue_white", cv2.bitwise_or(mask_blue, mask_white)),
    ]

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for c_name, mask in color_masks:
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            rect_area = float(w * h)
            area_ratio = rect_area / img_area

            if area_ratio < 0.005 or area_ratio > 0.94 or w < 16 or h < 16:
                continue

            ar = w / float(h)
            if ar < 0.42 or ar > 2.3:
                continue

            c_area = cv2.contourArea(cnt)
            hull = cv2.convexHull(cnt)
            hull_area = max(cv2.contourArea(hull), 1.0)
            solidity = hull_area / rect_area
            fill_solidity = c_area / hull_area

            if fill_solidity < 0.48 or solidity < 0.36:
                continue

            roi_gray = gray[y:y + h, x:x + w]
            internal_std = float(np.std(roi_gray))
            if internal_std < 18.0:
                continue

            ar_score = 1.0 - min(abs(ar - 1.0), 0.75)
            solidity_score = min(fill_solidity / 0.85, 1.0)
            contrast_score = min(internal_std / 55.0, 1.0)
            size_score = min((area_ratio / 0.15) ** 0.3, 1.0) if area_ratio < 0.6 else 0.85

            perimeter = max(cv2.arcLength(hull, True), 1.0)
            circularity = (4.0 * np.pi * hull_area) / (perimeter * perimeter)
            shape_score = min(circularity / 0.75, 1.0)

            color_bonus = 1.0 if c_name not in ("white",) else 0.86
            total_score = color_bonus * (
                0.28 * ar_score +
                0.24 * solidity_score +
                0.20 * shape_score +
                0.16 * contrast_score +
                0.12 * size_score
            )

            ox1 = max(0, int(round(x / scale)))
            oy1 = max(0, int(round(y / scale)))
            ox2 = min(orig_w, int(round((x + w) / scale)))
            oy2 = min(orig_h, int(round((y + h) / scale)))

            candidates.append({
                "bbox": (ox1, oy1, ox2, oy2),
                "score": float(total_score),
                "method": "hsv_contour",
                "color_group": c_name
            })

    candidates.sort(key=lambda item: item["score"], reverse=True)
    filtered: List[Dict[str, Any]] = []
    for cand in candidates:
        x1, y1, x2, y2 = cand["bbox"]
        area_c = max(1, (x2 - x1) * (y2 - y1))
        overlap = False
        for kept in filtered:
            kx1, ky1, kx2, ky2 = kept["bbox"]
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                union = area_c + max(1, (kx2 - kx1) * (ky2 - ky1)) - inter
                if inter / float(union) > 0.55:
                    overlap = True
                    break
        if not overlap:
            filtered.append(cand)
        if len(filtered) >= max_candidates:
            break

    return filtered


def crop_sign_with_margin(image: Image.Image, bbox: Tuple[int, int, int, int], margin_ratio: float = 0.04) -> Image.Image:
    """
    Cắt vùng biển báo từ bounding box kèm theo lề nhỏ (margin_ratio) và đưa về khung vuông
    giữ nguyên tỷ lệ hình học để đưa vào mạng CNN/MobileNet/ResNet.
    """
    w, h = image.size
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1

    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    aspect = bw / float(max(bh, 1))
    if 0.72 <= aspect <= 1.38:
        side = max(bw, bh) * (1.0 + 2.0 * margin_ratio)
        nx1 = int(round(cx - side / 2.0))
        ny1 = int(round(cy - side / 2.0))
        nx2 = int(round(cx + side / 2.0))
        ny2 = int(round(cy + side / 2.0))
    else:
        pad_x = bw * margin_ratio
        pad_y = bh * margin_ratio
        nx1 = int(round(x1 - pad_x))
        ny1 = int(round(y1 - pad_y))
        nx2 = int(round(x2 + pad_x))
        ny2 = int(round(y2 + pad_y))

    cx1, cy1 = max(0, nx1), max(0, ny1)
    cx2, cy2 = min(w, nx2), min(h, ny2)
    cropped = image.crop((cx1, cy1, cx2, cy2))
    return pad_to_square(cropped)
