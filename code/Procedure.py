import time
import numpy as np
import torch
from model import LightGCN, normalized_graph


@torch.no_grad()
def evaluate(model, graph, data, split='test', k=20):
    model.eval()
    x = model.computer(graph)
    target = getattr(data, split)
    output = []
    for start in range(0, data.n_users, 128):
        stop = min(start + 128, data.n_users)
        scores = x[start:stop] @ x[data.n_users:].T
        for u in range(start, stop):
            seen = data.train[u]
            if split == 'test':
                seen = np.concatenate([seen, data.val[u]])
            scores[u-start, torch.as_tensor(seen, device=scores.device)] = -torch.inf
        top = torch.topk(scores, k=min(k, data.n_items), dim=1).indices.cpu().numpy()
        for u in range(start, stop):
            if len(target[u]) == 0:
                continue
            hit = np.isin(top[u-start], target[u])
            discount = 1 / np.log2(np.arange(len(hit)) + 2)
            ndcg = float((hit * discount).sum() / discount[:min(len(target[u]), len(hit))].sum())
            output.append((u, ndcg, float(hit.sum() / len(target[u])), float(hit.mean())))
    return np.array(output)


def train(data, args, seed, method):
    start = time.perf_counter()
    torch.manual_seed(seed)
    model = LightGCN(data.n_users, data.n_items, args.dim, args.layers).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    graph = normalized_graph(data.edges, data.n_users, data.n_items, args.device)
    sample_rng = np.random.default_rng(seed + 10000)
    attack_rng = np.random.default_rng(seed + 20000)
    budget = max(1, int(args.edge_budget * len(data.edges)))
    candidates = data.candidates(attack_rng, budget) if method == 'adv' else None
    phi = np.zeros(budget)
    best_val, best_state, best_epoch = -np.inf, None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _ in range(args.steps):
            triples = tuple(torch.as_tensor(t, dtype=torch.long, device=args.device)
                            for t in data.sample(sample_rng, args.batch_size))
            clean, reg = model.bpr_loss(triples, graph)
            if method == 'adv' and epoch > args.warmup:
                p = 1 / (1 + np.exp(-phi))
                u = attack_rng.random(budget)
                mask_minus, mask_plus = u < p, u > (1 - p)
                gm = normalized_graph(np.concatenate([data.edges, candidates[mask_minus]]),
                                      data.n_users, data.n_items, args.device)
                gp = normalized_graph(np.concatenate([data.edges, candidates[mask_plus]]),
                                      data.n_users, data.n_items, args.device)
                perturbed, _ = model.bpr_loss(triples, gm)
                with torch.no_grad():
                    plus, _ = model.bpr_loss(triples, gp)

                gradient = (plus.item() - perturbed.detach().item()) * (u - .5)
                phi = np.clip(phi + args.attack_lr * gradient, -5, 5)
                loss = (clean + args.beta * perturbed) / (1 + args.beta) + args.decay * reg
            else:
                loss = clean + args.decay * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val = float(evaluate(model, graph, data, 'val', args.k)[:, 1].mean())
            history.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_ndcg=val))
            if val > best_val:
                best_val, best_epoch = val, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = evaluate(model, graph, data, 'test', args.k)
    return model, test, dict(seed=seed, method=method, best_epoch=best_epoch,
                            validation_ndcg=best_val, ndcg=float(test[:, 1].mean()),
                            recall=float(test[:, 2].mean()), precision=float(test[:, 3].mean()),
                            seconds=time.perf_counter()-start, history=history,
                            final_attack_probability=float((1/(1+np.exp(-phi))).mean()) if method=='adv' else None)
