import sys
from pathlib import Path

# Thiet lap UTF-8 output cho console Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from PIL import Image
import pandas as pd
import torch

from src.config import load_config
from src.models import TrafficSignCNN, get_transfer_model
from src.utils.dataset_matcher import DatasetMatcher, ensure_rgb
from src.utils.predictor import smart_predict_image


def load_class_mapping(csv_path: str | Path) -> dict:
    path = Path(csv_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    mapping = {}
    if path.exists():
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            c_id = int(row["class_id"])
            mapping[c_id] = {
                "code": str(row.get("sign_code", "")),
                "name_vi": str(row.get("sign_name_vi", f"Lớp {c_id}")),
                "category": str(row.get("category", "")),
                "description": str(row.get("description", ""))
            }
    return mapping


def predict_image(
    image_path: str,
    model_path: str = "checkpoints/best_model.pth",
    config_path: str = "configs/config.yaml",
    top_k: int = 5,
    threshold: float = 60.0,
    auto_crop: bool = True,
):
    cfg = load_config(config_path)
    class_names = load_class_mapping(cfg["data"]["labels_path"])

    img_p = Path(image_path)
    if not img_p.is_absolute():
        if (PROJECT_ROOT / img_p).exists():
            img_p = PROJECT_ROOT / img_p

    if not img_p.exists():
        print(f"[!] File anh khong ton tai: {image_path}")
        return

    with open(img_p, "rb") as fp:
        file_bytes = fp.read()

    image = ensure_rgb(Image.open(img_p))
    matcher = DatasetMatcher()

    device = torch.device("cuda" if torch.cuda.is_available() and cfg["project"]["device"] == "cuda" else "cpu")
    model_file = Path(model_path)
    if not model_file.is_absolute():
        model_file = PROJECT_ROOT / model_file

    model = None
    img_size = tuple(cfg["data"]["img_size"])
    if model_file.exists():
        checkpoint = torch.load(model_file, map_location=device, weights_only=False)
        num_classes = checkpoint.get("num_classes", cfg["model"]["num_classes"])
        model_name = checkpoint.get("model_name", cfg["model"]["name"])
        img_size = tuple(checkpoint.get("img_size", cfg["data"]["img_size"]))

        if model_name == "custom_cnn":
            model = TrafficSignCNN(num_classes=num_classes)
        else:
            model = get_transfer_model(model_name=model_name, num_classes=num_classes, pretrained=False)

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

    pred_res = smart_predict_image(
        image=image,
        model=model,
        device=device,
        matcher=matcher,
        img_size=img_size,
        file_bytes=file_bytes,
        top_k=top_k,
        auto_crop=auto_crop,
    )

    top_indices = pred_res["top_indices"]
    top_probs = pred_res["top_probs"]
    match_res = pred_res["match_res"]
    auto_bbox = pred_res["auto_bbox"]

    top1_id = top_indices[0]
    top1_prob = top_probs[0]
    top1_info = class_names.get(top1_id, {})

    print("\n=======================================================")
    print("  KET QUA NHAN DIEN BIEN BAO GIAO THONG (QCVN 41:2019)")
    print(f"  File anh: {img_p.name}")
    if auto_bbox is not None:
        x1, y1, x2, y2 = auto_bbox
        print(f"  [AUTO-ROI]: Da tu dong phat hien & cat vung bien bao tai ({x1}, {y1}) -> ({x2}, {y2})")
    print(f"  [MULTI-VIEW TTA]: Da danh gia to hop {pred_res['num_views_evaluated']} goc nhin & doi chieu mat na hinh thai")
    if match_res["matched"]:
        print(f"  [XAC THUC QUY CHUAN]: {match_res['match_type']} - Do chinh xac: {match_res['confidence']:.2f}%")
        print(f"  Chi tiet: {match_res['details']}")
    elif top1_prob < threshold:
        print(f"  [!] CANH BAO: Do tin cay thap ({top1_prob:.2f}% < {threshold:.2f}%)!")
        print("  Anh co the khong chua bien bao hop le hoac bien bao bi mo/khuat.")
    print("=======================================================")

    for rank, (prob, class_id) in enumerate(zip(top_probs, top_indices), start=1):
        info = class_names.get(class_id, {"code": "", "name_vi": f"Lớp {class_id}", "category": ""})
        code_str = f"[{info['code']}] " if info['code'] else ""
        print(f"Top {rank}: {code_str}{info['name_vi']} (ID: {class_id})")
        if info.get('category'):
            print(f"       Nhóm: {info['category']}")
        print(f"       Độ tin cậy: {prob:.2f}%\n")

    if top1_info.get("description"):
        print("-------------------------------------------------------")
        print("  Y NGHIA VA QUY DINH CHI TIET (QCVN 41:2019/BGTVT):")
        print("-------------------------------------------------------")
        print(top1_info["description"])
        print("=======================================================\n")

    return pred_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Du doan bien bao giao thong tu anh")
    parser.add_argument("--image", type=str, required=True, help="Duong dan toi file anh")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pth", help="Duong dan checkpoint")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Duong dan file config")
    parser.add_argument("--top_k", type=int, default=5, help="So luong top ket qua")
    parser.add_argument("--threshold", type=float, default=60.0, help="Nguong tin cay chap nhan (%)")
    parser.add_argument("--no_auto_crop", action="store_true", help="Tat tu dong phat hien vung bien bao")
    args = parser.parse_args()

    predict_image(args.image, args.model, args.config, args.top_k, args.threshold, auto_crop=not args.no_auto_crop)
