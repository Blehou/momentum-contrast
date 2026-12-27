# Article de référence

Kaiming He, Haoqi Fan, Yuxin Wu, Saining Xie et Ross Girshick. *Momentum Contrast for Unsupervised Visual Representation Learning*. CVPR 2020.

[Article sur arXiv](https://arxiv.org/abs/1911.05722) · [PDF](https://arxiv.org/pdf/1911.05722) · [Code des auteurs](https://github.com/facebookresearch/moco)

La section 3 décrit la file de clés et la mise à jour par momentum. La section 4.1 présente l’évaluation par classification linéaire sur des représentations gelées.

Dans [notre étude](../MNIST_MoCo.ipynb), nous adaptons l’entrée du ResNet-50 aux chiffres de 28 × 28 pixels en niveaux de gris. Nous utilisons une file de 16 384 clés et limitons le préentraînement à 50 époques.
