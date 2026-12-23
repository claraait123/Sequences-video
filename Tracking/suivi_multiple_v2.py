import cv2
import numpy as np
from numpy import genfromtxt
from KalmanFilter import KalmanFilter
import os
import glob


datasets="data"
dataset="images"

# Paramètres du tracker
distance_mini=10000       # seuil d'association piste/détection
distance_candidat=6000    # seuil d'association pour les candidats
min_hits=3                # détections consécutives avant de créer un ID
max_manques=15            # images sans détection avant de supprimer une piste
amortissement=0.9         # ralentissement de la vitesse pendant l'occultation
delai=200                 # ms entre deux images

rectangle=0
trace=0

dir_images=datasets+"/"+dataset+"/img1/"
fichier_label="det_yolo/yolo_det.txt"

if not os.path.exists(dir_images):
    print("Le repertoire n'existe pas ...", dir_images)
    quit()

if not os.path.exists(fichier_label):
    print("Le fichier de label n'existe pas ...", fichier_label)
    quit()

objets_points=[]
objets_id=[]
objets_KF=[]
objets_historique=[]
objets_manques=[]
candidats=[]


def distance(point, liste_points):
    distances=[]
    for p in liste_points:
        p=np.array(p).flatten()
        distances.append(np.sum((p[:2]-np.array(point[:2]))**2))
    return distances


def associer(points, cibles, seuil):
    """Association gloutonne : renvoie {indice_detection: indice_cible}."""
    if not len(points) or not len(cibles):
        return {}
    D=np.array([distance(p, cibles) for p in points], dtype=float)
    resultat={}
    for _ in range(min(len(points), len(cibles))):
        i, j=np.unravel_index(np.argmin(D), D.shape)
        if D[i, j]>seuil:
            break
        resultat[i]=j
        D[i, :]=np.inf
        D[:, j]=np.inf
    return resultat


def trace_historique(tab_points, longueur, couleur=(0, 255, 255)):
    historique=np.array(tab_points)
    nbr_point=len(historique)
    longueur=min(nbr_point, longueur)
    for i in range(nbr_point-1, nbr_point-longueur, -1):
        cv2.line(frame,
                 (int(historique[i-1, 0]), int(historique[i-1, 1])),
                 (int(historique[i, 0]), int(historique[i, 1])),
                 couleur,
                 2)


data=genfromtxt(fichier_label, delimiter=',')
if data.ndim==1:
    data=data.reshape(1, -1)
id_frame=1
id_objet=0

for image in sorted(glob.glob(dir_images+"*.jpg")):
    frame=cv2.imread(image)

    # Prédiction de l'ensemble des objets + affichage
    for id_obj in range(len(objets_points)):
        objets_manques[id_obj]+=1
        if objets_manques[id_obj]>1:
            # piste non mise à jour : on ralentit sa vitesse pour limiter la dérive
            objets_KF[id_obj].E[2:4]*=amortissement

        etat=objets_KF[id_obj].predict()
        etat=np.array(etat, dtype=np.int32).flatten()
        objets_points[id_obj]=np.array([etat[0], etat[1], etat[4], etat[5]])
        objets_historique[id_obj].append([etat[0], etat[1]])

        # rouge = piste mise à jour, orange = piste en occultation
        couleur=(0, 0, 255) if objets_manques[id_obj]<=1 else (0, 165, 255)

        cv2.circle(frame, (int(etat[0]), int(etat[1])), 5, couleur, 2)
        if rectangle:
            cv2.rectangle(frame,
                          (int(etat[0]-etat[4]/2), int(etat[1]-etat[5]/2)),
                          (int(etat[0]+etat[4]/2), int(etat[1]+etat[5]/2)),
                          couleur,
                          2)
        cv2.arrowedLine(frame,
                        (int(etat[0]), int(etat[1])),
                        (int(etat[0]+3*etat[2]), int(etat[1]+3*etat[3])),
                        color=couleur,
                        thickness=2,
                        tipLength=0.2)
        cv2.putText(frame,
                    "ID{:d}".format(objets_id[id_obj]),
                    (int(etat[0]-etat[4]/2), int(etat[1]-etat[5]/2)-5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2)

        if trace:
            trace_historique(objets_historique[id_obj], 42)

    # Détections de la frame courante
    mask=data[:, 0]==id_frame
    points=[]
    for d in data[mask, :]:
        if rectangle:
            cv2.rectangle(frame, (int(d[2]), int(d[3])), (int(d[2]+d[4]), int(d[3]+d[5])), (0, 255, 0), 2)
        xm=int(d[2]+d[4]/2)
        ym=int(d[3]+d[5]/2)
        cv2.circle(frame, (xm, ym), 2, (0, 255, 0), 2)
        points.append([xm, ym, int(d[4]), int(d[5])])

    # 1) Association détections -> pistes existantes
    assoc=associer(points, objets_points, distance_mini)
    for i_det, i_obj in assoc.items():
        objets_KF[i_obj].update(np.expand_dims(points[i_det], axis=-1))
        objets_manques[i_obj]=0

    # 2) Détections restantes -> candidats (confirmation sur plusieurs images)
    restants=[k for k in range(len(points)) if k not in assoc]
    cand_pts=[c["pt"] for c in candidats]
    assoc_c=associer([points[k] for k in restants], cand_pts, distance_candidat)

    nouveaux_candidats=[]
    for j, k in enumerate(restants):
        if j in assoc_c:
            c=candidats[assoc_c[j]]
            c["pt"]=points[k]
            c["n"]+=1
        else:
            c={"pt": points[k], "n": 1}

        if c["n"]>=min_hits:
            p=c["pt"]
            print("NOUVEAU", id_objet, p)
            objets_points.append(p)
            objets_KF.append(KalmanFilter(0.5, [p[0], p[1]], [p[2], p[3]]))
            objets_id.append(id_objet)
            objets_historique.append([])
            objets_manques.append(0)
            id_objet+=1
        else:
            nouveaux_candidats.append(c)
    candidats=nouveaux_candidats   # un candidat non revu cette image est abandonné

    # 3) Nettoyage : piste sortie de l'image ou perdue trop longtemps
    tab_id=[]
    for id_point in range(len(objets_points)):
        x, y=objets_points[id_point][0], objets_points[id_point][1]
        if x<-100 or y<-100 or x>frame.shape[1]+100 or y>frame.shape[0]+100:
            print("SUPPRESSION (sortie)", objets_id[id_point])
            tab_id.append(id_point)
        elif objets_manques[id_point]>max_manques:
            print("SUPPRESSION (perdue)", objets_id[id_point])
            tab_id.append(id_point)

    for index in sorted(tab_id, reverse=True):
        del objets_points[index]
        del objets_KF[index]
        del objets_id[index]
        del objets_historique[index]
        del objets_manques[index]

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (100, 100, 100), cv2.FILLED)
    message="Frame: {:03d}  Detections: {:d}  Pistes: {:d}  IDs crees: {:d}  [r]Rect: {:3}  [t]Trace: {:3}".format(
        id_frame, len(points), len(objets_points), id_objet,
        "ON" if rectangle else "OFF", "ON" if trace else "OFF")
    cv2.putText(frame, message, (10, 20), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)

    cv2.imshow("frame", frame)

    key=cv2.waitKey(delai)
    if key==ord('r'):
        rectangle=not rectangle
    if key==ord('t'):
        trace=not trace
    if key==ord('q'):
        break
    id_frame+=1

print("Total d'identifiants crees :", id_objet)
cv2.destroyAllWindows()