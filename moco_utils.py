"""Perte InfoNCE et file FIFO pour MoCo.

Exemple d'intégration dans la boucle

    # Une seule fois avant la boucle sur les époques
    queue = init_queue(C, K, device=device)

    # À chaque mini-batch, après le calcul de q et k dans le même ordre
    optimizer.zero_grad()
    loss = info_nce_loss(q, k, queue, tau=0.07)
    loss.backward()
    optimizer.step()
    # Mettre ici l'encodeur de clés à jour par momentum selon l'algorithme 1.
    queue = update_queue(queue, k)

Les lignes de q et k doivent provenir des mêmes images, dans le même ordre.
Le programme appelant calcule k sans gradient et gère la mise à jour par
momentum. La file se conserve d'une itération à l'autre.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_queue(C, K, device="cpu"):
    """Initialise K colonnes aléatoires de dimension C et de norme 1"""
    if C <= 0 or K <= 0:
        raise ValueError("C et K doivent être strictement positifs")

    queue = torch.randn(C, K, device=device)
    return F.normalize(queue, p=2, dim=0)


def info_nce_loss(q, k, queue, tau=0.07):
    """Calcule la perte moyenne en propageant les gradients vers q uniquement

    q et k ont la forme (N, C). La file a la forme (C, K).
    Les trois tenseurs contiennent des vecteurs non nuls de même type
    flottant et sont placés sur le même périphérique.
    """
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("La température doit être finie et strictement positive")
    if q.ndim != 2 or q.shape != k.shape or q.numel() == 0:
        raise ValueError("q et k doivent avoir la même forme (N, C) avec N et C positifs.")
    if queue.ndim != 2 or queue.shape[0] != q.shape[1] or queue.shape[1] == 0:
        raise ValueError("La Queue doit avoir la forme (C, K) avec K positif")

    # Chaque ligne de q est associée à la même ligne de k.
    q_norm = F.normalize(q, p=2, dim=1)
    k_norm = F.normalize(k.detach(), p=2, dim=1)
    queue_norm = F.normalize(queue.detach(), p=2, dim=0)

    l_pos = (q_norm * k_norm).sum(dim=1, keepdim=True)
    l_neg = q_norm @ queue_norm

    # La clé positive est toujours dans la colonne 0.
    logits = torch.cat([l_pos, l_neg], dim=1)
    labels = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)

    return nn.CrossEntropyLoss()(logits / tau, labels)


@torch.no_grad()
def update_queue(queue, k):
    """Renvoie la nouvelle file (C, K) après ajout des clés k de forme (N, C)

    Les colonnes vont de la plus ancienne à la plus récente
    Conserver la valeur renvoyée avec queue = update_queue(queue, k)
    """
    if queue.ndim != 2 or queue.numel() == 0:
        raise ValueError("La Queue doit être une matrice non vide de forme (C, K)")
    if k.ndim != 2 or k.shape[1] != queue.shape[0]:
        raise ValueError("Les clés doivent avoir la forme (N, C)")

    K = queue.shape[1]
    k = F.normalize(k, p=2, dim=1)

    # Ajout des nouvelles clés et conservation des K plus récentes.
    queue = torch.cat([queue, k.T], dim=1)
    return queue[:, -K:]

