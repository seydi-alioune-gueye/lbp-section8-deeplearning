"""Section 8 (suite) : MobileNetV2 pre-entraine (ImageNet) adapte a CNRPark avec Keras.

Deux phases par graine :
  A. base gelee : seule la nouvelle couche finale apprend ;
  B. fine-tuning : les 30 dernieres couches de la base apprennent aussi, a petit pas.
Meme decoupage que cnn_scratch.py. Le test n'est utilise qu'a la fin de chaque phase.

Usage : py cnn_mobilenet.py [decoupage.csv] [nombre_de_graines]
"""
import csv
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import matplotlib
import numpy as np
from keras import layers

import cnn_scratch as base_scratch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAILLE = 128
base_scratch.TAILLE = TAILLE


def construire():
    base = keras.applications.MobileNetV2(input_shape=(TAILLE, TAILLE, 3), include_top=False,
                                          weights="imagenet", pooling="avg")
    base.trainable = False
    entree = layers.Input((TAILLE, TAILLE, 3))
    x = layers.RandomFlip("horizontal")(entree)
    x = layers.RandomRotation(10 / 360)(x)
    x = layers.RandomBrightness(0.2, value_range=(0, 255))(x)
    x = keras.applications.mobilenet_v2.preprocess_input(x)  # valeurs entre -1 et 1
    x = base(x, training=False)
    x = layers.Dropout(0.3)(x)
    sortie = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(entree, sortie), base


def evaluer(modele, x, y):
    predit = (modele.predict(x, verbose=0)[:, 0] > 0.5).astype("int32")
    vn, fp, fn, vp = base_scratch.metriques(y, predit)
    return 100.0 * (vp + vn) / len(y), 100.0 * vp / (vp + fp) if vp + fp else 0.0, 100.0 * vp / (vp + fn), (vn, fp, fn, vp)


def main():
    decoupage = sys.argv[1] if len(sys.argv) > 1 else "decoupage.csv"
    graines = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    donnees = base_scratch.charger(decoupage)
    x_train, y_train = donnees["training"]
    x_test, y_test = donnees["test"]
    print(f"training {x_train.shape}, test {x_test.shape}, Keras {keras.__version__} "
          f"({keras.backend.backend()})", flush=True)

    lignes = []
    for graine in range(graines):
        keras.utils.set_random_seed(graine)
        modele, base = construire()
        arret = keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True)
        debut = time.time()

        modele.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
        h1 = modele.fit(x_train, y_train, validation_split=0.2, epochs=15, batch_size=32,
                        callbacks=[arret], verbose=0)
        a = evaluer(modele, x_test, y_test)

        base.trainable = True
        for couche in base.layers[:-30]:
            couche.trainable = False
        modele.compile(keras.optimizers.Adam(1e-5), "binary_crossentropy", metrics=["accuracy"])
        arret = keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True)
        h2 = modele.fit(x_train, y_train, validation_split=0.2, epochs=15, batch_size=32,
                        callbacks=[arret], verbose=0)
        b = evaluer(modele, x_test, y_test)
        duree = time.time() - debut

        print(f"graine {graine}: A base gelee {a[0]:.1f} % (precision {a[1]:.1f}, rappel {a[2]:.1f}) | "
              f"B fine-tuning {b[0]:.1f} % (precision {b[1]:.1f}, rappel {b[2]:.1f}, confusion "
              f"{b[3][0]}/{b[3][1]}/{b[3][2]}/{b[3][3]})  ({duree:.0f} s)", flush=True)
        lignes.append([graine, "A base gelee", a[0], a[1], a[2], *a[3], len(h1.history["loss"])])
        lignes.append([graine, "B fine-tuning", b[0], b[1], b[2], *b[3], len(h1.history["loss"]) + len(h2.history["loss"])])

    for phase in ("A base gelee", "B fine-tuning"):
        taux = [l[2] for l in lignes if l[1] == phase]
        print(f"{phase} : moyenne {np.mean(taux):.1f} % (ecart-type {np.std(taux):.1f}), "
              f"min {min(taux):.1f}, max {max(taux):.1f}")

    with open("resultats_cnn_mobilenet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["graine", "phase", "reconnaissance", "precision", "rappel", "vn", "fp", "fn", "vp", "epoques"])
        w.writerows([[l[0], l[1], round(l[2], 2), round(l[3], 2), round(l[4], 2), *l[5:]] for l in lignes])

    fig, ax = plt.subplots(figsize=(7, 4))
    larg = 0.38
    for i, (phase, couleur) in enumerate((("A base gelee", "#9aa5b1"), ("B fine-tuning", "#e07b39"))):
        ax.bar(np.arange(graines) + (i - 0.5) * larg, [l[2] for l in lignes if l[1] == phase], larg,
               label=phase, color=couleur)
    ax.axhline(99.0, color="gray", ls="--")
    ax.text(-0.4, 99.3, "LBP multi-echelle : 99,0 %", fontsize=8)
    ax.set_ylim(80, 101)
    ax.set_xlabel("graine")
    ax.set_ylabel("Reconnaissance sur le test (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("resultats_cnn_mobilenet.png", dpi=110)
    print("Ecrit : resultats_cnn_mobilenet.csv, resultats_cnn_mobilenet.png")


if __name__ == "__main__":
    main()
