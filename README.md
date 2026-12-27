# Classification de MNIST sous contrainte de 100 labels : approche par Momentum Contrast (MoCo)

[Notebook principal](MNIST_MoCo.ipynb) · [Expériences](test/) · [Composants de MoCo](composants_moco/) · [Article de référence](references/)

Avec seulement **10 images étiquetées par chiffre**, nous étudions comment exploiter les 59 900 autres images d’entraînement de MNIST pour améliorer la reconnaissance de chiffres manuscrits.

Notre meilleur résultat atteint **86,18 %** sur les 10 000 images de test. Nous l’obtenons en combinant le préentraînement MoCo, l’augmentation des données étiquetées et le fine-tuning partiel du ResNet-50.

## Résultats

| Modèle | Accuracy | F1-score macro |
|---|---:|---:|
| MLP | 75,21 % | 74,63 % |
| CNN | 84,82 % | 84,67 % |
| MoCo + Linear Probing | 83,08 % | 82,95 % |
| MoCo + Fine-Tuning partiel | 85,95 % | 85,83 % |
| **MoCo + Data Augmentation + Fine-Tuning partiel** | **86,18 %** | **86,00 %** |

Avec l’encodeur gelé, MoCo reste en dessous du CNN. En ajustant le dernier bloc de l’encodeur, nous dépassons le CNN de **1,13 point**. L’augmentation des données apporte ensuite **0,23 point** supplémentaire, soit 23 images correctement classées de plus.

Ces écarts décrivent un seul tirage des 100 images. Les architectures et les prétraitements diffèrent aussi entre les baselines et MoCo. La comparaison ne permet donc pas d’isoler le seul effet du préentraînement.

## Protocole expérimental

1. **Sélection des images.** Parmi les 60 000 images d’entraînement, nous tirons au hasard 10 images par chiffre (graine 42). Tous les modèles utilisent les mêmes 100 images étiquetées.
2. **Baselines.** Nous entraînons un MLP et un CNN sur ces 100 images et les standardisons à partir de leurs propres statistiques.
3. **Préentraînement.** Nous entraînons un ResNet-50 adapté à MNIST pendant 50 époques sur les 59 900 images restantes, sans utiliser leurs étiquettes. MoCo apprend à rapprocher deux vues d’une même image parmi 16 384 clés négatives.
4. **Classification.** Nous entraînons un classifieur linéaire sur les 2 048 caractéristiques de l’encodeur gelé. Pour le fine-tuning partiel, nous ajustons aussi les convolutions du dernier bloc (`layer4`). Les couches de Batch Normalization restent gelées.

Toutes les variantes MoCo conservent la moyenne et l’écart-type des 59 900 images. À l’évaluation, chaque modèle applique sa propre standardisation aux mêmes 10 000 images de test.

## Expériences complémentaires

Les six notebooks réutilisent les poids du même encodeur MoCo. La validation croisée à cinq plis porte uniquement sur les 100 images étiquetées.

| Notebook | Accuracy moyenne en validation | Accuracy sur le test |
|---|---:|---:|
| [01 · Optimisation du classifieur linéaire par Grid Search](test/01_Grid_Search.ipynb) | 78 % | 83,73 % |
| [02 · Normalisation L2 des représentations](test/02_Normalisation_L2.ipynb) | 83 % | 83,65 % |
| [03 · Augmentation des données supervisées](test/03_Augmentation_supervisee.ipynb) | 77 % | 83,38 % |
| [04 · Fine-Tuning partiel de l’encodeur MoCo](test/04_Fine_tuning_partiel.ipynb) | 79 % | 85,95 % |
| [05 · Combinaison de la Data Augmentation et du Fine-Tuning partiel](test/05_Augmentation_Fine_tuning.ipynb) | 79 % | 86,18 % |
| [06 · Combinaison de la Data Augmentation, du Fine-Tuning partiel et de la normalisation L2](test/06_Augmentation_Fine_tuning_L2.ipynb) | 65 % | 74,96 % |

La normalisation L2 obtient le meilleur score en validation. La variante 05 arrive en tête sur le test. Comme nous avons consulté les résultats de plusieurs variantes sur ce même jeu de test, ce classement reste exploratoire.

## Organisation du dépôt

| Chemin | Contenu |
|---|---|
| [MNIST_MoCo.ipynb](MNIST_MoCo.ipynb) | Étude complète, des données à la discussion des résultats |
| [composants_moco/](composants_moco/) | Travaux du groupe sur les différentes briques de MoCo |
| [test/](test/) | Six expériences complémentaires |
| `test/resultats/` | Tableaux et matrices de confusion des expériences |
| [references/](references/) | Article scientifique et implémentation des auteurs |
| [checkpoints/](checkpoints/) | Description des poids à générer ou à fournir localement |
| `data/` | Images MNIST téléchargées à l’exécution et exclues de Git |

## Reproduire les expériences

Depuis un environnement Python dédié, lancer les commandes suivantes.

```bash
git clone https://github.com/Blehou/momentum-contrast.git
cd momentum-contrast
python -m pip install -r requirements.txt
python -m jupyter lab
```

Un GPU est recommandé pour le préentraînement. Pour utiliser CUDA, choisir une installation de [PyTorch](https://pytorch.org/get-started/locally/) adaptée à la machine.

- **Depuis le début** — Ouvrir le notebook principal à la racine. Le chapitre 2 télécharge MNIST et le chapitre 4 génère les [poids MoCo](checkpoints/README.md). Le préentraînement a pris environ 9 h 50 lors de notre exécution.
- **Avec les poids disponibles** — Placer les fichiers dans `checkpoints/` et lancer directement les notebooks de `test/`. Chacun peut être exécuté indépendamment.
- **Pour la comparaison du chapitre 6** — Conserver les fichiers `resultats_test.csv` et `confusion_test.csv` des expériences 04 et 05 dans leurs sous-dossiers respectifs. Le notebook recherche les résultats dans `test/resultats/` ou `resultats/` selon le répertoire de travail utilisé.

## Référence

Kaiming He, Haoqi Fan, Yuxin Wu, Saining Xie et Ross Girshick. [*Momentum Contrast for Unsupervised Visual Representation Learning*](https://arxiv.org/abs/1911.05722), CVPR 2020.

## Licence

Le code du projet est distribué sous [licence MIT](LICENSE).
