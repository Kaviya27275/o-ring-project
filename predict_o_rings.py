import os
import numpy as np
from PIL import Image
import cv2
import torch
import torchvision
from torchvision.transforms import functional as F
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

# ---------- PATHS ----------
ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "models")
RESULT_DIR = os.path.join(ROOT, "results")
TEST_DIR = os.path.join(ROOT, "test_images")  # put NEW images here

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

# ---------- PHYSICAL CONSTRAINTS ----------
MIN_OD_MM = 8.7
MAX_OD_MM = 133.65

# TODO: calibrate this using a known ring; for now use an approximate value
MM_PER_PIXEL = 0.20  # example: 0.10 mm per pixel


def get_model_for_inference(num_classes=2):
    # base model with COCO weights
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights="COCO_V1"
    )

    # update heads to match how we trained
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, 256, num_classes
    )
    return model


def load_trained_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model_for_inference(num_classes=2)
    weight_path = os.path.join(MODEL_DIR, "orings_maskrcnn.pth")
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.to(device)
    model.eval()
    print("Loaded trained Mask R-CNN from:", weight_path)
    return model, device


def predict_on_folder(score_thresh=0.5, min_area=200, max_area=1e6):
    model, device = load_trained_model()

    image_files = [
        f for f in os.listdir(TEST_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    if not image_files:
        print("No images found in", TEST_DIR)
        print("Put your NEW O-ring images there and run again.")
        return

    print("\n===== PREDICTION ON TEST IMAGES (with OD filter) =====")
    with torch.no_grad():
        for fname in sorted(image_files):
            img_path = os.path.join(TEST_DIR, fname)
            img = Image.open(img_path).convert("RGB")
            img_tensor = F.to_tensor(img).to(device)

            out = model([img_tensor])[0]
            scores = out["scores"].cpu().numpy()
            boxes = out["boxes"].cpu().numpy()

            if scores.size == 0:
                print(f"{fname}: No predictions")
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
                diameter_px = max(width_px, height_px)
                diameter_mm = diameter_px * MM_PER_PIXEL

                if MIN_OD_MM <= diameter_mm <= MAX_OD_MM:
                    final_scores.append(score)
                    final_boxes.append(box)

            final_scores = np.array(final_scores)
            final_boxes = np.array(final_boxes) if final_boxes else np.zeros((0, 4))

            count = len(final_scores)
            print(f"{fname}: Detected O-rings = {count} (after score+area+OD filters)")

            # draw
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            for box, score in zip(final_boxes, final_scores):
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img_cv, f"{score:.2f}", (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            out_path = os.path.join(
                RESULT_DIR, f"TEST_{os.path.splitext(fname)[0]}_pred_od_filtered.jpg"
            )
            cv2.imwrite(out_path, img_cv)

    print("\nAnnotated predictions saved in:", RESULT_DIR)


if __name__ == "__main__":
    predict_on_folder(score_thresh=0.5, min_area=200, max_area=1e6)
