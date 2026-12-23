import glob, time, os
import numpy as np
from ultralytics import YOLO
import cv2


# Paramètres
dataset = "data/images"
modele = "yolov8n.pt"
conf_min = 0.4
iou_nms = 0.5
taille = 640
ratio_min = 1.5
rayon_statique = 15
seuil_statique = 0.6

imgs = sorted(glob.glob(dataset + "/img1/*.jpg"))
model = YOLO(modele)

H_img = cv2.imread(imgs[0]).shape[0] # hauteur de l'image
h_min, h_max = 0.08*H_img, 0.75*H_img

os.makedirs("det_yolo", exist_ok=True)
sortie = "det_yolo/yolo_det.txt"

# Passe 1 : détection + filtres de taille et de forme
t0 = time.time()
nb_brut = 0
dets = []
for i, p in enumerate(imgs, start=1):
    r = model(p, classes=[0], conf=conf_min, iou=iou_nms, imgsz=taille, verbose=False)[0]
    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        nb_brut += 1
        w, h = x2 - x1, y2 - y1
        if w <= 0 or not (h_min <= h <= h_max):
            continue
        if h / w < ratio_min:
            continue
        dets.append((i, x1, y1, w, h, c))
dt = time.time() - t0

# Passe 2 : suppression des détections statiques
nb_garde = 0
if dets:
    D = np.array(dets)
    centres = np.stack([D[:, 1] + D[:, 3] / 2, D[:, 2] + D[:, 4] / 2], axis=1)
    frames = D[:, 0]
    statique = np.zeros(len(D), dtype=bool)
    for k in range(len(D)):
        proche = np.linalg.norm(centres - centres[k], axis=1) < rayon_statique
        nb_images = len(np.unique(frames[proche]))
        statique[k] = nb_images > seuil_statique * len(imgs)

    with open(sortie, "w") as f:
        for (i, x, y, w, h, c), s in zip(dets, statique):
            if s:
                continue
            f.write(f"{int(i)},-1,{x:.1f},{y:.1f},{w:.1f},{h:.1f},{c:.3f},-1,-1,-1\n")
            nb_garde += 1

print(f"{modele} conf={conf_min}: {len(imgs)} images, {nb_brut} brutes, {len(dets)} après taille/forme, "
      f"{nb_garde} après filtre statique, {dt:.1f}s ({dt/len(imgs)*1000:.0f} ms/image)")

