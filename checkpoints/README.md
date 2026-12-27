# Poids MoCo

Le chapitre 4 du [notebook principal](../MNIST_MoCo.ipynb) enregistre deux fichiers locaux dans ce dossier.

| Fichier | Utilisation |
|---|---|
| `moco_encoder.pth` | Réutiliser l’encodeur préentraîné pour la classification |
| `moco_checkpoint.pth` | Reprendre le préentraînement avec son état complet ou extraire l’encodeur |

Les [six expériences complémentaires](../test/) utilisent les mêmes poids préentraînés pour partir du même encodeur et faciliter la comparaison des approches.

## Téléchargement et utilisation

Le préentraînement de 50 époques a duré près de 10 heures. Pour reproduire les expériences sans relancer cette étape, nous mettons les deux fichiers à disposition sur [Google Drive](https://drive.google.com/drive/folders/1heCAYkJx3S75mgueZMAz0VRXfAOYahLN?usp=drive_link).

Pour exécuter les six expériences, seul le fichier `moco_encoder.pth` est nécessaire. Le fichier `moco_checkpoint.pth` peut aussi servir à charger l’encodeur. Il contient en plus les informations nécessaires pour reprendre le préentraînement.

Placez le fichier téléchargé dans le dossier `checkpoints/` à la racine du projet. Les notebooks le détectent automatiquement. Si vous le conservez ailleurs, indiquez son chemin dans la variable `POIDS` du notebook concerné.
