# dataset.py
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Optional, List, Tuple

VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

class ImageMaskDataset(Dataset):
    """
    Dataset for directory layout:
      root/
        train/
          good/
          bad/
        test/
          good/
          bad/
        ground_truth/
          good/
          bad/

    Returns: (img_tensor, mask_tensor, label, img_path)
      - img_tensor: torch.float32, CHW, values in [0,1]
      - mask_tensor: torch.uint8, HW, binary {0,1}
      - label: int (0 for good, 1 for bad)
    """
    def __init__(
        self,
        root_dir: str,
        split: str = "train",              # "train" or "test"
        image_size: Tuple[int,int]=(256,256), # (H, W)
        normalize: bool = False,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        allowed_img_exts: Optional[List[str]] = None,
    ):
        self.root = Path(root_dir)
        assert self.root.exists(), f"Root not found: {root_dir}"
        assert split in ("train", "test"), "split must be 'train' or 'test'"
        self.split = split
        self.image_size = image_size  # (H,W)
        self.normalize = normalize
        self.mean = torch.tensor(mean).view(3,1,1)
        self.std  = torch.tensor(std).view(3,1,1)

        self.allowed_img_exts = allowed_img_exts if allowed_img_exts is not None else list(VALID_EXTS)
        # build lists from split/good and split/bad
        self.samples = []  # list of tuples: (img_path: Path, class_name: "good"/"bad", label:int)

        for cls_name, label in (("good", 0), ("bad", 1)):
            dir_path = self.root / self.split / cls_name
            if not dir_path.exists():
                # silently skip missing class folders
                continue
            # collect images using allowed extensions (case-insensitive)
            for ext in self.allowed_img_exts:
                for p in dir_path.glob(f"*{ext}"):
                    if p.is_file():
                        self.samples.append((p, cls_name, label))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {self.root / self.split} (checked extensions {self.allowed_img_exts})")

        # ground truth base folder (may or may not exist)
        self.gt_base = self.root / "ground_truth"

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        # PIL resize expects (width, height)
        img = img.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # HWC, [0,1]
        tensor = torch.from_numpy(arr).permute(2,0,1).contiguous()  # CHW
        return tensor

    def _load_mask_from_path(self, path: Path) -> torch.Tensor:
        mask = Image.open(path).convert("L")  # single channel
        mask = mask.resize((self.image_size[1], self.image_size[0]), Image.NEAREST)
        arr = np.asarray(mask, dtype=np.uint8)
        arr = (arr > 0).astype(np.uint8)
        return torch.from_numpy(arr)  # HW, uint8

    def _find_gt_mask(self, img_path: Path, cls_name: str) -> Optional[Path]:
        """
        Look for mask under root/ground_truth/<cls_name>/<img_stem>.(allowed ext)
        Return Path if found else None.
        """
        if not (self.gt_base.exists() and (self.gt_base / cls_name).exists()):
            return None
        stem = img_path.stem
        candidate_dir = self.gt_base / cls_name
        for ext in self.allowed_img_exts:
            candidate = candidate_dir / (stem + ext)
            if candidate.exists():
                return candidate
        # also try lowercase stem + ext / uppercase ext variants (typically covered by allowed_img_exts)
        return None

    def _create_dummy_mask(self) -> torch.Tensor:
        h, w = self.image_size
        arr = np.zeros((h, w), dtype=np.uint8)
        return torch.from_numpy(arr)

    def __getitem__(self, idx):
        img_path, cls_name, label = self.samples[idx]
        img = self._load_image(img_path)

        if self.normalize:
            img = (img - self.mean) / self.std

        # find GT mask (if exists), otherwise dummy mask
        mask = None
        gt_mask_path = self._find_gt_mask(img_path, cls_name)
        if gt_mask_path is not None:
            mask = self._load_mask_from_path(gt_mask_path)
            #temporary 
            is_segmented = True
        else:
            mask = self._create_dummy_mask()
            #temporary 
            is_segmented = False

        # runtime assertions for safety
        assert img.dtype == torch.float32
        assert mask.dtype == torch.uint8 or mask.dtype == torch.int64 or mask.dtype == torch.int32
        # ensure binary
        # convert to uint8 if not already
        if mask.dtype != torch.uint8:
            mask = mask.to(torch.uint8)
        unique_vals = torch.unique(mask)
        # This will pass for empty (all zeros) or binary masks
        assert set(unique_vals.tolist()).issubset({0,1}), f"Mask unique values: {unique_vals}"

        # return tuple: (image_tensor, mask_tensor, label, img_path)
        return {
            'image': img,
            'mask': mask,
            'label' : label,
            'is_segmented': is_segmented,
            'image_path': str(img_path),
            'mask_path': str(gt_mask_path) if gt_mask_path else ""
        }
    
