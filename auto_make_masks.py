import os
import cv2
import numpy as np

# --------------------------------------------------
# PATHS
# --------------------------------------------------
# Root = folder where THIS file is located
ROOT = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(ROOT, "images")
MASK_DIR = os.path.join(ROOT, "masks")
DEBUG_DIR = os.path.join(ROOT, "debug_circles")

os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(DEBUG_DIR, exist_ok=True)

# --------------------------------------------------
# HOUGH CIRCLE PARAMETERS (TUNE HERE IF NEEDED)
# --------------------------------------------------
DP = 1.2          # accumulator resolution (1.2 is usually fine)
MIN_DIST = 40     # minimum distance between circle centers (pixels)
PARAM1 = 120      # higher Canny edge threshold
PARAM2 = 40       # accumulator threshold (higher -> fewer circles)
MIN_RADIUS = 30   # min radius of ring in pixels  (adjust)
MAX_RADIUS = 80   # max radius of ring in pixels  (adjust)


def make_mask_for_image(img_path, out_mask_path, out_debug_path):
    img = cv2.imread(img_path)
    if img is None:
        print("Could not read:", img_path)
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 5)

    # --------------- Hough circle detection ---------------
    circles = cv2.HoughCircles(
        gray_blur,
        cv2.HOUGH_GRADIENT,
        dp=DP,
        minDist=MIN_DIST,
        param1=PARAM1,
        param2=PARAM2,
        minRadius=MIN_RADIUS,
        maxRadius=MAX_RADIUS,
    )

    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    debug_img = img.copy()

    if circles is not None:
        circles = np.uint16(np.around(circles[0]))

        diameters_px = []

        for idx, (x, y, r) in enumerate(circles, start=1):
            # each ring gets its own label value in the mask
            cv2.circle(mask, (x, y), r, idx, thickness=-1)

            # draw circles on debug image (green outer, red center)
            cv2.circle(debug_img, (x, y), r, (0, 255, 0), 2)
            cv2.circle(debug_img, (x, y), 2, (0, 0, 255), 3)

            diameters_px.append(2 * r)

        print(os.path.basename(img_path), "-> rings found:", len(circles))

        # extra info for calibration / report
        diameters_px = np.array(diameters_px)
        print(
            f"   diameter_px: min={diameters_px.min()}, "
            f"max={diameters_px.max()}, avg={diameters_px.mean():.1f}"
        )
    else:
        print(os.path.basename(img_path), "-> no circles found")

    # save mask and debug image
    cv2.imwrite(out_mask_path, mask)
    cv2.imwrite(out_debug_path, debug_img)


def main():
    files = [
        f for f in os.listdir(IMG_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if not files:
        print("No images found in", IMG_DIR)
        return

    for fname in files:
        in_path = os.path.join(IMG_DIR, fname)
        base = os.path.splitext(fname)[0]

        out_mask_path = os.path.join(MASK_DIR, base + ".png")
        out_debug_path = os.path.join(DEBUG_DIR, base + "_circles.jpg")

        make_mask_for_image(in_path, out_mask_path, out_debug_path)

    print("\nMask generation finished.")
    print("Check:")
    print("  - masks folder        -> label masks used for training")
    print("  - debug_circles folder -> visual check of detected rings")


if __name__ == "__main__":
    main()
