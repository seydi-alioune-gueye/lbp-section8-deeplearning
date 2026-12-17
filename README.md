# Deep learning avec Keras : classification de places de parking

## Sujet

Le cours demande une seconde classification, avec le deep learning, évaluée avec
les mêmes métriques que le LBP (matrice de confusion, précision, rappel) et avec
la configuration de la machine. Ce dépôt reprend le problème des sections 2 à 5
(place libre ou occupée, [CNRPark-Patches-150x150](http://cnrpark.it/dataset/CNRPark-Patches-150x150.zip))
avec [Keras](https://keras.io/) 3.16.0, sur **exactement les mêmes images**.

## Données et découpage

- 500 images d'entraînement et 500 de test par classe : ce sont celles des
  sections 2 à 5, issues du même mélange (graine 42). Le fichier
  [decoupage.csv](decoupage.csv) est produit par [decoupage.cpp](decoupage.cpp),
  qui reprend la fonction de ces sections.
- Dans l'entraînement, 20 % des images (tirées par Keras) servent de **validation**
  pour arrêter l'entraînement au bon moment : chaque réseau apprend donc sur 800 images.
- **Le test n'est utilisé qu'une fois**, à la fin de chaque entraînement.
- Classe 0 = libre, classe 1 = occupée (positive pour la précision et le rappel,
  comme aux sections précédentes).
- 5 entraînements avec 5 graines aléatoires différentes : un réseau de neurones
  donne un résultat un peu différent à chaque entraînement, d'où une moyenne.

## Deux réseaux

### [cnn_scratch.py](cnn_scratch.py) : CNN entraîné de zéro

Images 96x96 en couleur, 3 blocs convolution + pooling (16, 32, 64 filtres), puis
moyenne globale, dropout 0,3 et une sortie sigmoïde. Augmentation faite par Keras
pendant l'entraînement seulement (miroir, rotation de ±10°, luminosité), comme à
la section 5.

### [cnn_mobilenet.py](cnn_mobilenet.py) : MobileNetV2 pré-entraîné

[MobileNetV2](https://keras.io/api/applications/mobilenet/) avec les poids ImageNet
fournis par Keras (images 128x128), et une nouvelle couche de sortie. Deux phases :

- **A, base gelée :** seule la nouvelle couche apprend (pas 1e-3).
- **B, fine-tuning :** les 30 dernières couches de MobileNetV2 apprennent aussi, à petit
  pas (1e-5).

## Résultats (test : 1 000 images, moyenne de 5 graines)

![Courbes du CNN de zéro](images/courbes_cnn_scratch.png)

![MobileNetV2 par graine](images/resultats_cnn_mobilenet.png)

| Méthode | Reconnaissance | Précision | Rappel | Min - max |
|---|---|---|---|---|
| CNN de zéro | 88,7 % | 85,2 % | 94,3 % | 84,0 - 92,6 % |
| MobileNetV2, base gelée | 96,4 % | 96,8 % | 96,1 % | 95,8 - 97,4 % |
| **MobileNetV2, fine-tuning** | **97,5 %** | 96,9 % | 98,2 % | 97,1 - 98,0 % |
| *Rappel : LBP simple (section 3)* | 97,2 % | | | un seul calcul |
| *Rappel : LBP multi-échelle (section 4)* | **99,0 %** | | | un seul calcul |

Matrices de confusion (vrais négatifs, faux positifs, faux négatifs, vrais
positifs) pour chaque graine : [resultats_cnn_scratch.csv](resultats_cnn_scratch.csv),
[resultats_cnn_mobilenet.csv](resultats_cnn_mobilenet.csv). Exemple, MobileNetV2 avec
fine-tuning, graine 3 : 488 / 12 / 13 / 487. Sortie complète :
[log_mobilenet.txt](log_mobilenet.txt).

## Analyse

- Le **pré-entraînement apporte 9 points** par rapport à un réseau de zéro, avec les
  mêmes images : 800 images suffisent mal pour apprendre des filtres visuels de
  zéro, alors que MobileNetV2 les a déjà appris sur ImageNet.
- Le CNN de zéro est instable : de 84,0 à 92,6 % selon la graine, et sa courbe de
  validation oscille. Il prédit trop souvent « occupée » (rappel 94,3 %, précision 85,2 %).
- Le **fine-tuning gagne environ 1 point** sur la base gelée et réduit l'écart entre
  graines.
- Le **LBP multi-échelle (99,0 %) reste meilleur** que le meilleur réseau (97,5 %),
  avec un calcul bien plus simple et rapide : avec 500 images par classe, un
  descripteur fait main est difficile à battre.
- **Limites :** un seul découpage training/test, avec des images issues des mêmes
  caméras. Les réseaux sont petits, et les réglages (taille d'image, nombre de
  couches dégelées, pas d'apprentissage) n'ont pas été optimisés.

## Lancer

1. Produire le découpage (facultatif, le fichier est fourni) : compiler
   `decoupage.cpp` comme aux sections précédentes, puis `LBP.exe C:/CNRPark decoupage.csv`.
2. Installer les paquets Python : `py -m pip install keras torch opencv-python numpy matplotlib`.
3. Lancer, dans le dossier du dépôt :

```text
py cnn_scratch.py decoupage.csv 5
py cnn_mobilenet.py decoupage.csv 5
```

Le second script télécharge au premier lancement les poids MobileNetV2 (environ 9,4 Mo)
dans le cache de Keras. Keras utilise ici **PyTorch** comme moteur (`KERAS_BACKEND=torch`,
défini dans les scripts), sans TensorFlow. Durée : environ 70 s par entraînement pour
le CNN de zéro, et 5 à 7 minutes par graine pour MobileNetV2, sur le processeur.

## Environnement

- Windows 11, Python 3.14, Keras 3.16.0 avec PyTorch 2.15 (processeur seul)
- Intel Core Ultra 7 256V, 16 Go de RAM, sans carte graphique dédiée
- Pour `decoupage.cpp` : Visual Studio Community 2026 (C++), OpenCV 4.14.0

## Données et modèle (non inclus)

- Images : [CNRPark-Patches-150x150](http://cnrpark.it/dataset/CNRPark-Patches-150x150.zip),
  à extraire dans `C:\CNRPark`.
- Poids MobileNetV2 : téléchargés automatiquement par Keras (licence Apache 2.0).

## Autres sections

- [Section 1](https://github.com/seydi-alioune-gueye/lbp-section1-descripteur)
- [Section 2](https://github.com/seydi-alioune-gueye/lbp-section2-classification)
- [Section 3](https://github.com/seydi-alioune-gueye/lbp-section3-metriques)
- [Section 4](https://github.com/seydi-alioune-gueye/lbp-section4-multiechelle)
- [Section 5](https://github.com/seydi-alioune-gueye/lbp-section5-augmentation)
- [Section 6](https://github.com/seydi-alioune-gueye/lbp-section6-multivues)
