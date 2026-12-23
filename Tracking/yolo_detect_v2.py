import glob, time, os
from ultralytics import YOLO

dataset = "MOT15/train/PETS09-S2L1"
imgs = sorted(glob.glob(dataset + "/img1/*.jpg"))
model = YOLO("yolov8n.pt")
conf_min = 0.3

os.makedirs("det_yolo", exist_ok=True)
sortie = "det_yolo/yolo_det.txt"

t0 = time.time()
nb = 0
with open(sortie, "w") as f:
    for i, p in enumerate(imgs, start=1): 
        r = model(p, classes=[0], conf=0.5, iou=0.5, imgsz=960, verbose=False)[0]
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            w, h = x2-x1, y2-y1
            if h < 40 or h > 200:
                continue
            if h/w < 1.2:
                continue
            f.write(f"{i},-1,{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},{c:.3f},-1,-1,-1\n")
            nb += 1

dt = time.time() - t0
print(f"{len(imgs)} images, {nb} détections, {dt:.1f}s ({dt/len(imgs)*1000:.0f} ms/image)")
