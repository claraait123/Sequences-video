# Sequences-video
Dépôt des TP du module Analyse de Séquences Vidéos

## TP : Tracking (Kalman + YOLO)

### Contenu

| Fichier | Rôle |
|---|---|
| `KalmanFilter.py` | Filtre de Kalman (fourni avec le TP) |
| `suivi_multiple_v1.py` | Tracker de base, corrigé (distance entre centres, meilleure paire). Lit `det_yolo/yolo_det.txt`, séquence PETS09-S2L1 |
| `suivi_multiple_v2.py` | Tracker adapté aux détections YOLO (confirmation sur 3 images, tolérance aux occultations de 15 images). Lit `data/images` |
| `yolo_detect_v1.py` | YOLO brut (conf 0,3) |
| `yolo_detect_v2.py` | + conf 0,5, imgsz 960, filtres de taille et de forme |
| `yolo_detect_v3.py` | + seuils de taille relatifs à l'image et filtre des détections statiques. Lit `data/images` |
| `video_to_images.py` | Découpe la vidéo mp4 en images numérotées |

### Données (non incluses dans le zip)

- **MOT15** (PETS09-S2L1, TUD-Stadtmitte): <https://motchallenge.net/data/MOT15/>. À placer dans `MOT15/train/`.
- **Code et données du TP** (KalmanFilter, version Unix OpenCV4): <https://helios2.mi.parisdescartes.fr/~lomn/Cours/CV/SeqVideo/Material/Tracking/>
- **Vidéo externe (Pexels, passage piéton, libre de droits)**: <https://www.pexels.com/video/pedestrians-in-the-streets-of-toronto-city-in-ontario-canada-14365420/>
  À enregistrer sous `data/14365420-hd_1920_1080_60fps.mp4`.
- **Modèle** `yolov8n.pt`: téléchargé automatiquement par Ultralytics au premier lancement.

### Utilisation 

1. **Video de Pexels**

python video_to_images.py  
python yolo_detect_v3.py  
python suivi_multiple_v2.py  

2. **Séquences MOT15**

(PETS09-S2L1, TUD-Stadtmitte): modifier la variable `dataset` en haut de `yolo_detect_*.py`, puis lancer `yolo_detect_*.py` et `suivi_multiple_*.py`. Dans `suivi_multiple_v2.py`, mettre `datasets="MOT15/train"` et `dataset="PETS09-S2L1"` (ou `TUD-Stadtmitte`).

Les détections sont écrites dans `det_yolo/yolo_det.txt`. Ce fichier est écrasé à chaque lancement de `yolo_detect`.

## Commandes du suivi

- `r`: affiche ou masque les rectangles
- `t`: affiche ou masque les trajectoires
- `q`: quitte

Couleurs: vert = détection, rouge = piste mise à jour, orange = piste en occultation.
