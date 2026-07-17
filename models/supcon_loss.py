"""
Supervised Contrastive Loss (Khosla et al., 2020) -- versione "Out"
(log dentro la sommatoria sui positivi), implementata in modo vettorizzato
tramite una matrice di similarita' NxN e maschere booleane, invece della
doppia sommatoria esplicita della formula.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        features: (N, D) -- gia' assunte NON normalizzate in ingresso;
                  la normalizzazione avviene qui dentro, cosi' il chiamante
                  non deve ricordarsene ogni volta.
        labels:   (N,) long tensor, char_id di ogni campione nel batch.

        returns: scalar loss
        """
        device = features.device
        N = features.size(0)

        if N < 2:
            # non c'e' nessuna coppia possibile in un batch di 1 elemento
            return torch.tensor(0.0, device=device, requires_grad=True)

        z = F.normalize(features, dim=-1)

        # matrice di similarita' NxN, scalata dalla temperatura
        sim_matrix = torch.matmul(z, z.T) / self.temperature  # (N, N)

        # maschera per escludere la diagonale (i con se stesso) da A(i)
        self_mask = torch.eye(N, dtype=torch.bool, device=device)

        # stabilita' numerica: sottraggo il massimo per riga prima dell'exp
        # (log-sum-exp trick), esclusa la diagonale dal calcolo del massimo
        sim_matrix_masked_for_max = sim_matrix.masked_fill(self_mask, float("-inf"))
        row_max = sim_matrix_masked_for_max.max(dim=1, keepdim=True).values.detach()
        sim_matrix_stable = sim_matrix - row_max

        exp_sim = torch.exp(sim_matrix_stable)
        exp_sim = exp_sim.masked_fill(self_mask, 0.0)  # A(i): tutti tranne i stesso

        # log-probabilita' della softmax su tutta la riga A(i)
        log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)  # (N, 1)
        log_prob = sim_matrix_stable - log_denom  # (N, N), log p(a | i) per ogni a

        # maschera dei positivi: stessa label, esclusa la diagonale
        labels = labels.view(-1, 1)
        positive_mask = (labels == labels.T) & (~self_mask)  # (N, N)

        n_positives_per_anchor = positive_mask.sum(dim=1)  # (N,)

        # media dei log_prob sui soli positivi, per ogni anchor
        sum_log_prob_positives = (positive_mask * log_prob).sum(dim=1)  # (N,)

        # anchor senza nessun positivo nel batch: escludili dalla loss invece
        # di dividere per zero. Con un P-K sampler ben progettato (K>=2)
        # questo dovrebbe capitare raramente.
        valid_anchors = n_positives_per_anchor > 0

        if valid_anchors.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        mean_log_prob_positive = torch.zeros_like(sum_log_prob_positives)
        mean_log_prob_positive[valid_anchors] = (
            sum_log_prob_positives[valid_anchors] / n_positives_per_anchor[valid_anchors]
        )

        loss = -mean_log_prob_positive[valid_anchors].mean()

        return loss
