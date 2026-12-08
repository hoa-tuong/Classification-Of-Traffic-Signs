import sys
import random
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.sign_detector import extract_template_mask

DATA_DIR = PROJECT_ROOT / "data"
TEMPLATES_DIR = DATA_DIR / "templates"
PROCESSED_DIR = DATA_DIR / "processed"
LABELS_CSV = DATA_DIR / "class_labels.csv"


def generate_natural_background(w: int, h: int, bg_type: str = None) -> np.ndarray:
    """
    Sinh nền thực tế đa dạng (BGR):
    - white_web: Nền trắng/xám sáng (giống ảnh tải từ Google/Web/Tài liệu luật)
    - sky: Bầu trời xanh / mây trắng
    - greenery: Cây cối / tán lá ven đường
    - street_split: Nửa trên bầu trời/cây cối + nửa dưới mặt đường/tòa nhà + cột biển báo
    - building: Tường nhà / đô thị
    - asphalt: Mặt đường nhựa / bê tông
    """
    if bg_type is None:
        bg_type = random.choices(
            ["white_web", "sky", "greenery", "street_split", "building", "asphalt"],
            weights=[0.24, 0.16, 0.18, 0.20, 0.12, 0.10],
            k=1
        )[0]

    if bg_type == "white_web":
        val = random.randint(235, 255)
        bg = np.full((h, w, 3), val, dtype=np.uint8)
        if random.random() < 0.3:
            noise = np.random.randint(-6, 6, (h, w, 3), dtype=np.int16)
            bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return bg

    elif bg_type == "sky":
        c1 = np.array([random.randint(190, 255), random.randint(185, 240), random.randint(105, 185)], dtype=np.float32)
        c2 = np.array([random.randint(220, 255), random.randint(220, 255), random.randint(205, 255)], dtype=np.float32)
        grad = np.linspace(0, 1, h)[:, None, None]
        bg = (c1 * (1 - grad) + c2 * grad).astype(np.uint8)
        bg = np.tile(bg, (1, w, 1))

    elif bg_type == "greenery":
        base_g = np.array([random.randint(20, 65), random.randint(75, 155), random.randint(25, 75)], dtype=np.int16)
        noise = np.random.randint(-35, 35, (h, w, 3), dtype=np.int16)
        bg = np.clip(base_g + noise, 0, 255).astype(np.uint8)
        bg = cv2.GaussianBlur(bg, (7, 7), 0)

    elif bg_type == "street_split":
        # Nửa trên trời hoặc cây, nửa dưới đường/nhà, có cột biển báo ở giữa
        horizon = random.randint(int(h * 0.35), int(h * 0.65))
        top_bg = generate_natural_background(w, horizon, random.choice(["sky", "greenery"]))
        bot_bg = generate_natural_background(w, h - horizon, random.choice(["asphalt", "building"]))
        bg = np.vstack([top_bg, bot_bg])
        # Vẽ cột sắt biển báo phía sau
        pole_w = random.randint(max(6, w // 18), max(10, w // 10))
        pole_x = w // 2 + random.randint(-w // 12, w // 12)
        pole_color = random.randint(90, 175)
        cv2.rectangle(bg, (pole_x - pole_w // 2, h // 3), (pole_x + pole_w // 2, h), (pole_color, pole_color, pole_color), -1)

    elif bg_type == "building":
        base_b = np.array([random.randint(130, 210), random.randint(140, 215), random.randint(150, 225)], dtype=np.int16)
        noise = np.random.randint(-25, 25, (h, w, 3), dtype=np.int16)
        bg = np.clip(base_b + noise, 0, 255).astype(np.uint8)

    else:  # asphalt
        gray_val = random.randint(70, 165)
        noise = np.random.randint(-18, 18, (h, w, 3), dtype=np.int16)
        bg = np.clip(gray_val + noise, 0, 255).astype(np.uint8)

    bg = cv2.GaussianBlur(bg, (5, 5), 0)
    return bg


def apply_random_shadow(img_bgr: np.ndarray) -> np.ndarray:
    """Mô phỏng bóng nắng chéo hoặc ánh sáng không đều ngoài đường."""
    if random.random() > 0.35:
        return img_bgr
    h, w = img_bgr.shape[:2]
    x1, y1 = random.randint(0, w), 0
    x2, y2 = random.randint(0, w), h
    yy, xx = np.mgrid[0:h, 0:w]
    side = (xx - x1) * (y2 - y1) - (yy - y1) * (x2 - x1)
    factor = random.uniform(0.58, 0.80)
    mask = np.where(side > 0, factor, 1.0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (19, 19), 0)
    return (img_bgr.astype(np.float32) * mask[:, :, None]).clip(0, 255).astype(np.uint8)


def augment_template_to_realistic(template_path: Path, target_size=(64, 64), is_eval=False, variant_idx: int = 0) -> Image.Image:
    """
    Biến đổi hình mẫu biển báo sang ảnh thực tế:
    1. Trích xuất mặt nạ chính xác của biển báo (loại bỏ hoàn toàn nền đen ở 4 góc).
    2. Biến đổi tỷ lệ (tight crop / medium crop / loose crop), góc xoay và phối cảnh 3D
       trên kênh RGBA trước khi ghép vào nền -> KHÔNG BAO GIỜ bị viền xám nhân tạo!
    """
    bgr = cv2.imread(str(template_path))
    h, w = bgr.shape[:2]

    # 1. Trích xuất mặt nạ foreground và cắt sát biển báo gốc
    sign_mask = extract_template_mask(bgr)
    ys, xs = np.where(sign_mask > 0)
    if len(xs) > 10 and len(ys) > 10:
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        bgr_tight = bgr[y1:y2, x1:x2]
        mask_tight = sign_mask[y1:y2, x1:x2]
    else:
        bgr_tight = bgr
        mask_tight = sign_mask

    rgb_tight = cv2.cvtColor(bgr_tight, cv2.COLOR_BGR2RGB)
    rgba_pil = Image.fromarray(np.dstack([rgb_tight, mask_tight]), mode="RGBA")

    # 2. Tạo khung canvas RGBA để đặt biển báo ở đa tỷ lệ (scale invariance)
    canvas_size = 256
    if variant_idx == 0:
        # Mẫu 0: Cắt sát chuẩn trên nền trắng (giống ảnh quy chuẩn / web)
        scale_ratio = 0.94 if not is_eval else 0.95
        bg_type = "white_web"
        max_rot = 4.0
        do_persp = False
    elif variant_idx == 1:
        # Mẫu 1: Cắt sát tuyệt đối (100% tight crop - giống ảnh sau khi Auto-ROI crop)
        scale_ratio = 0.99
        bg_type = random.choice(["white_web", "sky", "street_split"])
        max_rot = 8.0
        do_persp = False
    else:
        # Các mẫu còn lại: Đa dạng tỷ lệ từ 0.62 (có lề ngoại cảnh rộng) đến 0.96 (cận cảnh)
        scale_ratio = random.uniform(0.64, 0.96) if not is_eval else random.uniform(0.75, 0.95)
        bg_type = None
        max_rot = 18.0 if not is_eval else 10.0
        do_persp = (random.random() < (0.55 if not is_eval else 0.30))

    tw, th = rgba_pil.size
    max_side = max(tw, th)
    new_w = max(24, int(round(tw / float(max_side) * canvas_size * scale_ratio)))
    new_h = max(24, int(round(th / float(max_side) * canvas_size * scale_ratio)))
    sign_scaled = rgba_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas_rgba = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    # Dịch tâm ngẫu nhiên nhẹ để mô hình bất biến vị trí
    max_shift = int((canvas_size - max(new_w, new_h)) * 0.30)
    dx = random.randint(-max_shift, max_shift) if (max_shift > 2 and variant_idx >= 2) else 0
    dy = random.randint(-max_shift, max_shift) if (max_shift > 2 and variant_idx >= 2) else 0
    paste_x = (canvas_size - new_w) // 2 + dx
    paste_y = (canvas_size - new_h) // 2 + dy
    canvas_rgba.paste(sign_scaled, (paste_x, paste_y), sign_scaled)

    # 3. Xoay và biến dạng phối cảnh 3D trên kênh RGBA (nền ngoài giữ trong suốt alpha=0)
    rot_angle = random.uniform(-max_rot, max_rot)
    if abs(rot_angle) > 0.5:
        canvas_rgba = canvas_rgba.rotate(rot_angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0, 0))

    if do_persp:
        dist_scale = random.uniform(0.10, 0.25) if not is_eval else 0.14
        pt = transforms.RandomPerspective(distortion_scale=dist_scale, p=1.0, fill=(0, 0, 0, 0))
        canvas_rgba = pt(canvas_rgba)

    # 4. Ghép (Alpha Blend) lên nền thực tế hoặc nền trắng web
    rgba_arr = np.array(canvas_rgba)
    fg_rgb = rgba_arr[:, :, :3]
    fg_bgr = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2BGR)
    alpha = (rgba_arr[:, :, 3:4].astype(np.float32)) / 255.0
    # Làm mượt mép alpha để không bị răng cưa
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)[:, :, None]

    natural_bg = generate_natural_background(canvas_size, canvas_size, bg_type=bg_type)
    composite_bgr = (fg_bgr.astype(np.float32) * alpha + natural_bg.astype(np.float32) * (1.0 - alpha)).clip(0, 255).astype(np.uint8)

    # 5. Áp dụng bóng râm thực tế và nhiễu ánh sáng camera
    if not is_eval and variant_idx >= 2:
        composite_bgr = apply_random_shadow(composite_bgr)

    rgb_out = cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(rgb_out)

    # 6. Mô phỏng độ mờ quang học / lấy nét camera
    if variant_idx >= 2 and random.random() < (0.30 if not is_eval else 0.15):
        img_pil = img_pil.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.2)))

    # 7. Biến thiên độ sáng, độ tương phản, độ bão hòa màu thực tế
    if variant_idx >= 1:
        b_factor = random.uniform(0.75, 1.25) if not is_eval else random.uniform(0.90, 1.10)
        c_factor = random.uniform(0.78, 1.25) if not is_eval else random.uniform(0.90, 1.10)
        s_factor = random.uniform(0.75, 1.25) if not is_eval else random.uniform(0.90, 1.10)
        img_pil = ImageEnhance.Brightness(img_pil).enhance(b_factor)
        img_pil = ImageEnhance.Contrast(img_pil).enhance(c_factor)
        img_pil = ImageEnhance.Color(img_pil).enhance(s_factor)

    return img_pil.resize(target_size, Image.Resampling.LANCZOS)


def main():
    import pandas as pd
    from tqdm import tqdm
    from src.config import load_config

    cfg = load_config()
    target_size = tuple(cfg["data"].get("img_size", [128, 128]))

    random.seed(42)
    np.random.seed(42)
    df_labels = pd.read_csv(LABELS_CSV)
    print(f"[+] Loaded {len(df_labels)} official classes (target_size={target_size}).")

    tpl_map = {}
    for f in TEMPLATES_DIR.glob("*.png"):
        cid = int(f.stem.split("_")[0])
        tpl_map[cid] = f

    splits_config = {
        "train": 16,  # 16 realistic multi-scale & multi-background samples per class (4,000 train images)
        "val": 3,     # 3 validation samples per class (750 val images)
        "test": 3     # 3 test samples per class (750 test images)
    }

    # Tạo sẵn thư mục (không xóa thư mục gốc để tránh xung đột khóa đồng bộ OneDrive trên Windows)
    for split in splits_config:
        s_dir = PROCESSED_DIR / split
        s_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for split, count in splits_config.items():
        print(f"[+] Generating realistic samples for split '{split}' ({count} per class)...")
        for cid in tqdm(range(250), desc=f"Classes ({split})"):
            row = df_labels[df_labels["class_id"] == cid].iloc[0]
            tpl_path = tpl_map[cid]
            dest_dir = PROCESSED_DIR / split / str(cid)
            dest_dir.mkdir(parents=True, exist_ok=True)

            for i in range(count):
                is_eval = (split != "train")
                img_real = augment_template_to_realistic(
                    tpl_path,
                    target_size=target_size,
                    is_eval=is_eval,
                    variant_idx=i
                )

                fname = f"synth_{cid}_{split}_{i}.jpg"
                dest_file = dest_dir / fname
                img_real.save(dest_file, quality=93)

                rel_path = f"processed/{split}/{cid}/{fname}"
                records.append({
                    "crop_rel_path": rel_path,
                    "split": split,
                    "class_id": cid,
                    "sign_code": row["sign_code"],
                    "sign_name_vi": row["sign_name_vi"],
                    "category": row["category"],
                    "crop_w": target_size[0],
                    "crop_h": target_size[1]
                })

    df_summary = pd.DataFrame(records)
    summary_path = PROCESSED_DIR / "dataset_summary.csv"
    df_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[+] Saved {len(df_summary)} realistic samples to {summary_path}")

    # Cập nhật lại cache DatasetMatcher
    from src.utils.dataset_matcher import DatasetMatcher
    matcher = DatasetMatcher()
    matcher.rebuild_index()
    print("[+] Rebuilt DatasetMatcher index cache successfully!")


if __name__ == "__main__":
    main()
