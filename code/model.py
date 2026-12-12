import numpy as np
import torch
from torch import nn


def normalized_graph(edges, n_users, n_items, device='cpu'):
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    u, i = edges[:, 0], edges[:, 1] + n_users
    row, col = np.concatenate([u, i]), np.concatenate([i, u])
    degree = np.bincount(row, minlength=n_users + n_items).astype(float)
    weight = 1. / np.sqrt(degree[row] * degree[col])
    return torch.sparse_coo_tensor(
        torch.as_tensor(np.stack([row, col]), device=device),
        torch.as_tensor(weight, dtype=torch.float32, device=device),
        (n_users + n_items, n_users + n_items)).coalesce()


class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, dim=32, layers=2):
        super().__init__()
        self.n_users, self.layers = n_users, layers
        self.embedding = nn.Embedding(n_users + n_items, dim)
        nn.init.normal_(self.embedding.weight, std=.1)

    def computer(self, graph):
        x = self.embedding.weight
        values = [x]
        for _ in range(self.layers):
            x = torch.sparse.mm(graph, x)
            values.append(x)
        return torch.stack(values).mean(0)

    def bpr_loss(self, triples, graph):
        users, pos, neg = triples
        pos, neg = pos + self.n_users, neg + self.n_users
        x = self.computer(graph)
        delta = (x[users] * (x[pos] - x[neg])).sum(1)
        loss = nn.functional.softplus(-delta).mean()
        reg = sum(self.embedding(t).square().sum() for t in (users, pos, neg)) / (2 * len(users))
        return loss, reg
