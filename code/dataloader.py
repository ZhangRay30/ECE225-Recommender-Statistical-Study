import csv
import hashlib
from pathlib import Path
import numpy as np


class MovieLens:
    def __init__(self, path, split_seed=225, threshold=4.0):
        path = Path(path)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        self.user_ids = sorted({int(r['userId']) for r in rows})
        self.item_ids = sorted({int(r['movieId']) for r in rows})
        um = {v: i for i, v in enumerate(self.user_ids)}
        im = {v: i for i, v in enumerate(self.item_ids)}
        self.n_users, self.n_items = len(um), len(im)
        positive = [[] for _ in um]
        for r in rows:
            if float(r['rating']) >= threshold:
                positive[um[int(r['userId'])]].append(im[int(r['movieId'])])
        rng = np.random.default_rng(split_seed)
        self.train, self.val, self.test = [], [], []
        for items in positive:
            items = rng.permutation(np.array(sorted(set(items)), dtype=np.int64))
            nt = max(1, int(len(items) * .2)) if len(items) >= 3 else 0
            nv = max(1, int(len(items) * .1)) if len(items) >= 3 else 0
            self.test.append(items[:nt])
            self.val.append(items[nt:nt + nv])
            self.train.append(items[nt + nv:])
        self.active = np.array([u for u in range(self.n_users) if len(self.train[u])])
        self.train_mask = np.zeros((self.n_users, self.n_items), dtype=bool)
        for u, items in enumerate(self.train):
            self.train_mask[u, items] = True
        self.edges = np.array([(u, i) for u, items in enumerate(self.train) for i in items], dtype=np.int64)
        self.counts = self.train_mask.sum(axis=1)
        self.summary = dict(dataset='MovieLens latest-small (2018-09-26 snapshot)',
                            raw_ratings=len(rows), users=self.n_users, rated_items=self.n_items,
                            positive_threshold=threshold, train=len(self.edges),
                            validation=sum(map(len, self.val)), test=sum(map(len, self.test)),
                            split_seed=split_seed, ratings_sha256=self.sha256)

    def sample(self, rng, size):
        users = rng.choice(self.active, size=size)
        pos = np.array([rng.choice(self.train[u]) for u in users])
        neg = rng.integers(self.n_items, size=size)
        bad = self.train_mask[users, neg]
        while bad.any():
            neg[bad] = rng.integers(self.n_items, size=bad.sum())
            bad = self.train_mask[users, neg]

        return users, pos, neg

    def candidates(self, rng, budget):

        chosen = set()
        while len(chosen) < budget:
            u, i = int(rng.choice(self.active)), int(rng.integers(self.n_items))
            if not self.train_mask[u, i]:
                chosen.add((u, i))
        return np.array(sorted(chosen), dtype=np.int64).reshape(-1, 2)
