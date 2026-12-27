# Composants de MoCo

Nous avons développé les composants séparément avant de les réunir au chapitre 4 du [notebook principal](../MNIST_MoCo.ipynb). Celui-ci contient l’implémentation utilisée pour nos résultats.

| Fichier de travail | Branche d’origine |
|---|---|
| [MOCO_QUERY_ENCODER.ipynb](MOCO_QUERY_ENCODER.ipynb) | Quentin |
| [MOCO_nouvelles_cellules.ipynb](MOCO_nouvelles_cellules.ipynb) | Ines |
| [contrastive_loss_queue.ipynb](contrastive_loss_queue.ipynb) | Fayssal |

Pour suivre le calcul dans la section 4.3, commencer par les encodeurs, puis la file de clés, la mise à jour par momentum, le Shuffling Batch Normalization et la perte InfoNCE. La section 4.3.6 réunit ces éléments dans le modèle MoCo.
