"""Section 8 : petit CNN entraine de zero avec Keras (CNRPark : libre / occupee).

Meme decoupage que les sections 2 a 5 : 500 images d'entrainement et 500 de test
par classe (fichier decoupage.csv produit par decoupage.cpp). Le test n'est
utilise qu'une seule fois, a la fin de chaque entrainement.

Usage : py cnn_scratch.py [decoupage.csv] [nombre_de_graines]
"""
import csv
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")  # pas de TensorFlow necessaire

import cv2
import keras
import matplotlib
import numpy as np
from keras import layers

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAILLE = 96
EPOCHS = 40


def charger(decoupage):
    jeux = {"training": ([], []), "test": ([], [])}
    with open(decoupage, encoding="utf-8") as f:
        for ligne in csv.DictReader(f, delimiter=";"):
            image = cv2.imread(ligne["fichier"], cv2.IMREAD_COLOR)
            if image is None:
                sys.exit("Image illisible : " + ligne["fichier"])
            image = cv2.resize(image, (TAILLE, TAILLE), interpolation=cv2.INTER_AREA)
            jeux[ligne["jeu"]][0].append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            jeux[ligne["jeu"]][1].append(int(ligne["classe"]))
    return {k: (np.array(x, dtype="float32"), np.array(y, dtype="int32")) for k, (x, y) in jeux.items()}


def construire():
    return keras.Sequential([
        layers.Input((TAILLE, TAILLE, 3)),
        layers.Rescaling(1.0 / 255),
        layers.RandomFlip("horizontal"),       # augmentation (section 5), active seulement a l'entrainement
        layers.RandomRotation(10 / 360),
        layers.RandomBrightness(0.2, value_range=(0, 1)),
        layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),  # 0 = libre, 1 = occupee
    ])


def metriques(y, predit):
    vn = int(np.sum((y == 0) & (predit == 0)))
    fp = int(np.sum((y == 0) & (predit == 1)))
    fn = int(np.sum((y == 1) & (predit == 0)))
    vp = int(np.sum((y == 1) & (predit == 1)))
    return vn, fp, fn, vp


def main():
    decoupage = sys.argv[1] if len(sys.argv) > 1 else "decoupage.csv"
    graines = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    donnees = charger(decoupage)
    x_train, y_train = donnees["training"]
    x_test, y_test = donnees["test"]
    print(f"training {x_train.shape}, test {x_test.shape}, Keras {keras.__version__} "
          f"({keras.backend.backend()})", flush=True)

    lignes, courbes, meilleur = [], [], None
    for graine in range(graines):
        keras.utils.set_random_seed(graine)
        modele = construire()
        modele.compile("adam", "binary_crossentropy", metrics=["accuracy"])
        arret = keras.callbacks.EarlyStopping("val_loss", patience=8, restore_best_weights=True)
        debut = time.time()
        h = modele.fit(x_train, y_train, validation_split=0.2, epochs=EPOCHS, batch_size=32,
                       callbacks=[arret], verbose=0)
        duree = time.time() - debut
        predit = (modele.predict(x_test, verbose=0)[:, 0] > 0.5).astype("int32")
        vn, fp, fn, vp = metriques(y_test, predit)
        taux = 100.0 * (vp + vn) / len(y_test)
        precision = 100.0 * vp / (vp + fp) if vp + fp else 0.0
        rappel = 100.0 * vp / (vp + fn)
        epoques = len(h.history["loss"])
        print(f"graine {graine}: {taux:.1f} %  precision {precision:.1f}  rappel {rappel:.1f}  "
              f"({epoques} epoques, {duree:.0f} s)  confusion {vn}/{fp}/{fn}/{vp}", flush=True)
        lignes.append([graine, taux, precision, rappel, vn, fp, fn, vp, epoques, round(duree)])
        courbes.append(h.history)
        if meilleur is None or taux > meilleur[0]:
            meilleur = (taux, graine, (vn, fp, fn, vp))

    moyenne = np.mean([l[1] for l in lignes])
    ecart = np.std([l[1] for l in lignes])
    print(f"\nMoyenne sur {graines} graines : {moyenne:.1f} % (ecart-type {ecart:.1f}), "
          f"min {min(l[1] for l in lignes):.1f}, max {max(l[1] for l in lignes):.1f}")

    with open("resultats_cnn_scratch.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["graine", "reconnaissance", "precision", "rappel", "vn", "fp", "fn", "vp", "epoques", "secondes"])
        w.writerows([[l[0]] + [round(v, 2) if isinstance(v, float) else v for v in l[1:]] for l in lignes])

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for h in courbes:
        ax[0].plot(h["loss"], color="#3b82c4", alpha=0.5)
        ax[0].plot(h["val_loss"], color="#e07b39", alpha=0.5)
    ax[0].set_title("Perte : entrainement (bleu), validation (orange)")
    ax[0].set_xlabel("epoque")
    ax[1].bar(range(graines), [l[1] for l in lignes], color="#3b82c4")
    ax[1].axhline(99.0, color="gray", ls="--")
    ax[1].text(0, 99.4, "LBP multi-echelle : 99,0 %", fontsize=8)
    ax[1].set_ylim(50, 101)
    ax[1].set_title("Reconnaissance sur le test, par graine")
    ax[1].set_xlabel("graine")
    fig.tight_layout()
    fig.savefig("courbes_cnn_scratch.png", dpi=110)
    print("Ecrit : resultats_cnn_scratch.csv, courbes_cnn_scratch.png")


if __name__ == "__main__":
    main()
