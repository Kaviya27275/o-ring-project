import os
import numpy as np
from PIL import Image
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.transforms import functional as F
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

# ---------- PATHS (RELATIVE TO THIS FILE) ----------
ROOT = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(ROOT, "images")
MASK_DIR = os.path.join(ROOT, "masks")
MODEL_DIR = os.path.join(ROOT, "models")
RESULT_DIR = os.path.join(ROOT, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ---------- PHYSICAL CONSTRAINTS FROM SPEC ----------
# Outer diameter range in mm (given by you)
MIN_OD_MM = 8.7
MAX_OD_MM = 133.65

# IMPORTANT: mm per pixel (you should calibrate this from one known ring)
# For now, use an approximate value; adjust later for accuracy.
MM_PER_PIXEL = 0.20  # example: 0.10 mm per pixel


# ---------- DATASET USING AUTO MASKS ----------
class ORingDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.files = sorted(
            [f for f in os.listdir(img_dir)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        img_path = os.path.join(self.img_dir, fname)
        mask_path = os.path.join(
            self.mask_dir, os.path.splitext(fname)[0] + ".png"
        )

        img = Image.open(img_path).convert("RGB")
        mask_img = Image.open(mask_path).convert("L")

        img = F.to_tensor(img)
        mask = np.array(mask_img, dtype=np.uint8)

        # unique IDs for each ring (0 is background)
        obj_ids = np.unique(mask)[1:]  # ignore 0
        if obj_ids.size == 0:
            raise ValueError(f"No objects found in mask for {fname}")

        masks = mask == obj_ids[:, None, None]   # [N, H, W]

        boxes = []
        valid_masks = []
        for m in masks:
            ys, xs = np.where(m)
            if ys.size == 0 or xs.size == 0:
                continue

            xmin, xmax = xs.min(), xs.max()
            ymin, ymax = ys.min(), ys.max()

            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            valid_masks.append(m)

        if len(boxes) == 0:
            raise ValueError(f"No valid boxes for {fname} – check mask quality")

        boxes = torch.tensor(boxes, dtype=torch.float32)
        masks = torch.tensor(np.stack(valid_masks, axis=0), dtype=torch.uint8)
        labels = torch.ones((len(boxes),), dtype=torch.int64)  # 1 = ring

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([idx]),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


# ---------- MODEL (FINETUNE HEADS) ----------
def get_model():
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights="COCO_V1"
    )

    # box head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)

    # mask head
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, 256, 2
    )
    return model


# ---------- TRAIN ----------
def train():
    dataset = ORingDataset(IMG_DIR, MASK_DIR)
    print(f"Training on {len(dataset)} images")

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = get_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.SGD(
        params, lr=0.002, momentum=0.9, weight_decay=0.0005
    )

    num_epochs = 30  # for tiny dataset

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for imgs, targets in loader:
            imgs = [img.to(device) for img in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(imgs, targets)
            loss = sum(l for l in loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {epoch_loss:.4f}")

    model_path = os.path.join(MODEL_DIR, "orings_maskrcnn.pth")
    torch.save(model.state_dict(), model_path)
    print("Model saved to:", model_path)
    return model, device


# ---------- TEST & COUNT ALL IMAGES (WITH OD FILTER) ----------
def test_all(model, device, score_thresh=0.5, min_area=200, max_area=1e6):
    """
    Run inference on ALL images.
    - score_thresh: confidence threshold
    - min_area / max_area: filter by box size (pixels)
    Also filters by estimated outer diameter in mm using MM_PER_PIXEL.
    """
    model.eval()

    image_files = sorted(
        [f for f in os.listdir(IMG_DIR)
         if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    )

    if not image_files:
        print("No images found in", IMG_DIR)
        return

    print("\n===== PREDICTION (Mask R-CNN with OD filter) =====")
    with torch.no_grad():
        for fname in image_files:
            img_path = os.path.join(IMG_DIR, fname)
            img = Image.open(img_path).convert("RGB")
            img_tensor = F.to_tensor(img).to(device)

            out = model([img_tensor])[0]

            scores = out["scores"].cpu().numpy()
            boxes = out["boxes"].cpu().numpy()

            if scores.size == 0:
                print(f"{fname}: No predictions at all (scores empty)")
                continue

            # 1) filter by score
            keep_score = scores > score_thresh
            scores_k = scores[keep_score]
            boxes_k = boxes[keep_score]

            # 2) filter by area
            areas = (boxes_k[:, 2] - boxes_k[:, 0]) * (boxes_k[:, 3] - boxes_k[:, 1])
            keep_area = (areas > min_area) & (areas < max_area)
            scores_k = scores_k[keep_area]
            boxes_k = boxes_k[keep_area]

            # 3) filter by physical OD range using MM_PER_PIXEL
            final_scores = []
            final_boxes = []
            for box, score in zip(boxes_k, scores_k):
                x1, y1, x2, y2 = box
                width_px = x2 - x1
                height_px = y2 - y1
                # approximate outer diameter as the larger side
                diameter_px = max(width_px, height_px)
                diameter_mm = diameter_px * MM_PER_PIXEL

                if MIN_OD_MM <= diameter_mm <= MAX_OD_MM:
                    final_scores.append(score)
                    final_boxes.append(box)

            final_scores = np.array(final_scores)
            final_boxes = np.array(final_boxes) if final_boxes else np.zeros((0, 4))

            count = len(final_scores)
            print(
                f"{fname}: Detected O-rings = {count} "
                f"(after score+area+OD filters)"
            )

            # draw detections
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            for box, score in zip(final_boxes, final_scores):
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img_cv, f"{score:.2f}", (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            base = os.path.splitext(fname)[0]
            out_path = os.path.join(RESULT_DIR, f"{base}_pred_od_filtered.jpg")
            cv2.imwrite(out_path, img_cv)

    print("\nAnnotated results with OD filter saved in:", RESULT_DIR)


if __name__ == "__main__":
    model, device = train()
    # Final counting: score + area + OD constraints
    test_all(model, device, score_thresh=0.5, min_area=200, max_area=1e6)
