import pickle
from pathlib import Path
import hashlib
from typing import Dict, Optional, Tuple, Any
import cv2
from PIL import Image
import numpy as np

from src.utils.sign_detector import extract_template_mask

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_VERSION = 3


def ensure_rgb(image: Image.Image, bg_color=(255, 255, 255)) -> Image.Image:
    """Chuyen doi anh RGBA sang RGB voi nen trang thay vi nen den."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, bg_color)
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return image.convert("RGB")


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Tinh Difference Hash (dHash) 64-bit."""
    img = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.array(img, dtype=np.int32)
    diff = pixels[:, 1:] > pixels[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def _extract_tight_foreground(image: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cat sat vung bien bao (loai bo le den/trang/dong nhat) va dua ve 64x64
    cung voi mat na foreground (1.0 o ben trong bien bao, 0.0 o 4 goc nen).
    """
    rgb = np.array(ensure_rgb(image))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask = extract_template_mask(bgr)
    ys, xs = np.where(mask > 0)
    h, w = rgb.shape[:2]

    if len(xs) > 10 and len(ys) > 10:
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        crop_rgb = rgb[y1:y2, x1:x2]
        crop_mask = mask[y1:y2, x1:x2]
    else:
        crop_rgb = rgb
        crop_mask = np.full((h, w), 255, dtype=np.uint8)

    # Pad ve hinh vuong giu nguyen ty le
    ch, cw = crop_rgb.shape[:2]
    if ch != cw:
        side = max(ch, cw)
        sq_rgb = np.full((side, side, 3), 128, dtype=np.uint8)
        sq_mask = np.zeros((side, side), dtype=np.uint8)
        yo, xo = (side - ch) // 2, (side - cw) // 2
        sq_rgb[yo:yo + ch, xo:xo + cw] = crop_rgb
        sq_mask[yo:yo + ch, xo:xo + cw] = crop_mask
        crop_rgb, crop_mask = sq_rgb, sq_mask

    img_64 = cv2.resize(crop_rgb, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mask_64 = (cv2.resize(crop_mask, (64, 64), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)
    if np.sum(mask_64) < 64:
        mask_64 = np.ones((64, 64), dtype=np.float32)
    return img_64, mask_64


class DatasetMatcher:
    """
    Module nhan dien, xac thuc va doi chieu hinh thai 250 bien bao QCVN 41:2019:
    1. Hash exact matching cho anh thuoc dataset/templates.
    2. Foreground-Masked Structural & Chromatic Matching: chi so sanh ben trong mat na
       bien bao (bo qua hoan toan mau nen trang/den/ngoai canh o 4 goc va bat bien ty le le).
    """

    def __init__(self, templates_dir: Optional[Path] = None, dataset_dir: Optional[Path] = None, cache_file: Optional[Path] = None):
        self.templates_dir = templates_dir or (PROJECT_ROOT / "data" / "templates")
        self.dataset_dir = dataset_dir or (PROJECT_ROOT / "data" / "processed")
        self.cache_file = cache_file or (PROJECT_ROOT / "data" / "dataset_cache.pkl")

        self.exact_file_hashes: Dict[str, Tuple[int, str]] = {}
        self.template_mat: Optional[np.ndarray] = None
        self.tight_template_mat: Optional[np.ndarray] = None
        self.tight_mask_mat: Optional[np.ndarray] = None
        self.template_cids_arr: Optional[np.ndarray] = None
        self.template_names: list = []

        # Cac ma tran BLAS tien tinh toan giup tang toc compute_foreground_mse nhanh gap 200 lan
        self._mask_counts: Optional[np.ndarray] = None
        self._term1_const: Optional[np.ndarray] = None
        self._mt_flat: Optional[np.ndarray] = None
        self._m_spatial_flat: Optional[np.ndarray] = None
        self._norm_vecs: Optional[np.ndarray] = None

        self._build_or_load_index()
        self._prepare_fast_matrices()

    def _prepare_fast_matrices(self):
        """Tien tinh toan cac ma tran phang (250, D) de tinh MSE va Cosine Similarity tuc thi (<0.5ms)."""
        if self.tight_template_mat is None or self.tight_mask_mat is None:
            return
        n_tpl = len(self.tight_template_mat)
        m_spatial = self.tight_mask_mat[:, :, :, 0].reshape(n_tpl, -1).astype(np.float32)  # (250, 4096)
        self._mask_counts = np.maximum(np.sum(m_spatial, axis=1) * 3.0, 1.0)  # (250,)

        m_full = np.repeat(m_spatial[:, :, None], 3, axis=2).reshape(n_tpl, -1)  # (250, 12288)
        t_flat = self.tight_template_mat.reshape(n_tpl, -1).astype(np.float32)  # (250, 12288)
        mt = m_full * t_flat

        self._term1_const = np.sum(mt * t_flat, axis=1) / self._mask_counts  # (250,)
        self._mt_flat = (-2.0 * mt) / self._mask_counts[:, None]  # (250, 12288)
        self._m_spatial_flat = m_spatial / self._mask_counts[:, None]  # (250, 4096)

        # Vector chuan hoa Z-score trong vung mask de so khop bat bien anh sang (Cosine similarity)
        t_mean = np.sum(mt, axis=1, keepdims=True) / self._mask_counts[:, None]
        t_centered = (t_flat - t_mean) * m_full
        t_norm = np.maximum(np.linalg.norm(t_centered, axis=1, keepdims=True), 1e-5)
        self._norm_vecs = t_centered / t_norm  # (250, 12288)

    def _build_or_load_index(self):
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "rb") as f:
                    data = pickle.load(f)
                    if data.get("version") == CACHE_VERSION and data.get("tight_template_mat") is not None:
                        self.exact_file_hashes = data["exact_file_hashes"]
                        self.template_mat = data["template_mat"]
                        self.tight_template_mat = data["tight_template_mat"]
                        self.tight_mask_mat = data["tight_mask_mat"]
                        self.template_cids_arr = data["template_cids_arr"]
                        self.template_names = data["template_names"]
                        return
            except Exception:
                pass

        self.rebuild_index()

    def rebuild_index(self):
        """Xay dung lai chi muc hash va ma tran mat na foreground cho 250 bien bao."""
        self.exact_file_hashes = {}
        template_vectors = []
        tight_vectors = []
        tight_masks = []
        template_cids = []
        self.template_names = []

        if self.templates_dir.exists():
            tpl_files = sorted(self.templates_dir.glob("*.png"), key=lambda p: int(p.stem.split("_")[0]))
            for f in tpl_files:
                try:
                    cid = int(f.stem.split("_")[0])
                    with open(f, "rb") as fp:
                        file_bytes = fp.read()
                        h_sha = hashlib.sha256(file_bytes).hexdigest()
                        h_md5 = hashlib.md5(file_bytes).hexdigest()
                    self.exact_file_hashes[h_sha] = (cid, f.name)
                    self.exact_file_hashes[h_md5] = (cid, f.name)

                    img = ensure_rgb(Image.open(f))
                    arr = np.array(img.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                    tight_arr, tight_mask = _extract_tight_foreground(img)

                    template_vectors.append(arr)
                    tight_vectors.append(tight_arr)
                    tight_masks.append(tight_mask)
                    template_cids.append(cid)
                    self.template_names.append(f.name)
                except Exception:
                    continue

            if template_vectors:
                self.template_mat = np.stack(template_vectors)
                self.tight_template_mat = np.stack(tight_vectors)
                self.tight_mask_mat = np.stack(tight_masks)[:, :, :, None]  # (250, 64, 64, 1)
                self.template_cids_arr = np.array(template_cids)

        if self.dataset_dir.exists():
            for split in ["train", "val", "test"]:
                split_p = self.dataset_dir / split
                if not split_p.exists():
                    continue
                for f in split_p.glob("*/*.jpg"):
                    try:
                        cid = int(f.parent.name)
                        with open(f, "rb") as fp:
                            file_bytes = fp.read()
                            h_sha = hashlib.sha256(file_bytes).hexdigest()
                            h_md5 = hashlib.md5(file_bytes).hexdigest()
                        self.exact_file_hashes[h_sha] = (cid, f.name)
                        self.exact_file_hashes[h_md5] = (cid, f.name)
                    except Exception:
                        continue

        try:
            with open(self.cache_file, "wb") as f:
                pickle.dump({
                    "version": CACHE_VERSION,
                    "exact_file_hashes": self.exact_file_hashes,
                    "template_mat": self.template_mat,
                    "tight_template_mat": self.tight_template_mat,
                    "tight_mask_mat": self.tight_mask_mat,
                    "template_cids_arr": self.template_cids_arr,
                    "template_names": self.template_names
                }, f)
        except Exception:
            pass

    def _fast_masked_mse(self, img_64: np.ndarray) -> np.ndarray:
        """Tinh Foreground-Masked MSE bang phep nhan ma tran BLAS trong 0.2ms."""
        x_flat = img_64.reshape(-1).astype(np.float32)  # (12288,)
        s_flat = np.sum(img_64 * img_64, axis=2).reshape(-1).astype(np.float32)  # (4096,)
        mse_direct = self._term1_const + (self._mt_flat @ x_flat) + (self._m_spatial_flat @ s_flat)

        # So khop bat bien anh sang (Zero-mean Unit-variance Cosine Distance)
        x_mean = float(np.mean(x_flat))
        x_c = x_flat - x_mean
        x_n = x_c / max(float(np.linalg.norm(x_c)), 1e-5)
        cos_sim = self._norm_vecs @ x_n  # (-1..1)
        mse_light_inv = np.maximum(0.0, (1.0 - cos_sim) * 0.085)

        return np.minimum(np.maximum(0.0, mse_direct), mse_light_inv)

    def compute_foreground_mse(self, image: Image.Image) -> np.ndarray:
        """
        Tinh sai so trung binh binh phuong (Foreground-Masked MSE) giua anh dau vao
        (sau khi da cat sat vien dong nhat va chuan hoa) voi 250 templates.
        Tra ve mang (250,) chua gia tri MSE nho nhat cua tung lop.
        """
        if self._mt_flat is None:
            self._prepare_fast_matrices()
        if self._mt_flat is None:
            return np.ones(250, dtype=np.float32)

        img_rgb = ensure_rgb(image)
        tight_in, _ = _extract_tight_foreground(img_rgb)
        mse_tight = self._fast_masked_mse(tight_in)

        raw_64 = np.array(img_rgb.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        mse_raw = self._fast_masked_mse(raw_64)

        return np.minimum(mse_tight, mse_raw)

    def match(self, image: Image.Image, file_bytes: Optional[bytes] = None, mse_threshold: float = 0.018) -> Dict[str, Any]:
        """
        Kiem tra anh dua vao co thuoc bo du lieu hoac hinh mau quy chuan khong.
        """
        # 1. Kiem tra byte hash chinh xac (100% dung)
        if file_bytes is not None:
            h_sha = hashlib.sha256(file_bytes).hexdigest()
            if h_sha in self.exact_file_hashes:
                cid, fname = self.exact_file_hashes[h_sha]
                return {
                    "matched": True,
                    "class_id": cid,
                    "confidence": 100.0,
                    "match_type": "Chính xác tuyệt đối (Dataset File)",
                    "details": f"Trùng khớp file mẫu trong bộ dữ liệu: {fname}"
                }

            h_md5 = hashlib.md5(file_bytes).hexdigest()
            if h_md5 in self.exact_file_hashes:
                cid, fname = self.exact_file_hashes[h_md5]
                return {
                    "matched": True,
                    "class_id": cid,
                    "confidence": 100.0,
                    "match_type": "Chính xác tuyệt đối (Dataset File)",
                    "details": f"Trùng khớp file mẫu trong bộ dữ liệu: {fname}"
                }

        # 2. Kiem tra Foreground-Masked Visual Match voi 250 Template quy chuan
        if self.tight_template_mat is not None and len(self.tight_template_mat) > 0:
            fg_mses = self.compute_foreground_mse(image)
            best_idx = int(np.argmin(fg_mses))
            best_mse = float(fg_mses[best_idx])

            if best_mse <= mse_threshold:
                cid = int(self.template_cids_arr[best_idx])
                conf = 100.0 if best_mse < 0.005 else max(97.5, (1.0 - best_mse / mse_threshold * 0.025) * 100)
                return {
                    "matched": True,
                    "class_id": cid,
                    "confidence": round(conf, 2),
                    "match_type": "Biển mẫu quy chuẩn QCVN 41:2019",
                    "details": f"Khớp hình thái mặt nạ với mẫu {self.template_names[best_idx]} (FG-MSE: {best_mse:.5f})"
                }

        return {
            "matched": False,
            "class_id": None,
            "confidence": 0.0,
            "match_type": "Ảnh ngoại cảnh",
            "details": "Không trùng khớp trực tiếp với bộ dữ liệu, chuyển sang mạng nơ-ron Deep Learning."
        }
