from torchvision import transforms


def get_train_transforms(img_size: tuple[int, int] = (128, 128)):
    """
    Tập hợp các phép biến đổi tăng cường dữ liệu (Data Augmentation) bảo toàn nền tự nhiên,
    tránh tạo viền xám nhân tạo ở góc ảnh.
    """
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomApply([
            transforms.RandomResizedCrop(img_size, scale=(0.82, 1.0), ratio=(0.90, 1.10))
        ], p=0.6),
        transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.22, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


def get_val_transforms(img_size: tuple[int, int] = (128, 128)):
    """Phép chuẩn hóa dành cho tập validation và test (không xoay/biến dạng)."""
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
