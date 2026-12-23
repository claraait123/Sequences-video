import cv2, os


video = "data/14365420-hd_1920_1080_60fps.mp4" 
sortie = "data/images/img1"
largeur_max = 960
pas = 1
max_images = 300 

os.makedirs(sortie, exist_ok=True)
cap = cv2.VideoCapture(video)
print("FPS :", cap.get(cv2.CAP_PROP_FPS), "taille :", cap.get(3), "x", cap.get(4), "images :", cap.get(7))

n = 0
i = 0
while n < max_images:
    ok, frame = cap.read()
    if not ok:
        break
    if i % pas == 0:
        h, w = frame.shape[:2]
        if w > largeur_max:
            frame = cv2.resize(frame, (largeur_max, int(h * largeur_max / w)))
        n += 1
        cv2.imwrite(f"{sortie}/{n:06d}.jpg", frame)
    i += 1
cap.release()
print(n, "images écrites dans", sortie)