"""Experiment 40: patterns in the learner state (clusters, PCA, states before a win).

Usage: python3 -I analyse.py <collect.tsv> <out-dir>
Reads an `rl-value collect` table, writes results.json and figures (fig-*.png) into <out-dir>.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COUNTS = ["cities", "income", "units", "levels", "techs"]
SCALE = np.array([3.0, 20.0, 12.0, 14.0, 20.0])  # experiment 38's feature scaling (core/src/afterstate.rs)
TURNS = 30
RIDGE = 1e-4
SEED = 40


def load(path):
    a = np.loadtxt(path, comments="#", skiprows=2, dtype=np.int64)
    seed, turn, x, score, term, act = a[:, 0], a[:, 1], a[:, 2:7].astype(float), a[:, 7].astype(float), a[:, 8], a[:, 9]
    games = np.unique(seed)
    ti = np.where(term == 1)[0]
    final = dict(zip(seed[ti], score[ti]))
    won = dict(zip(seed[ti], act[ti]))
    endturn = dict(zip(seed[ti], turn[ti]))
    rows = term == 0
    return dict(
        seed=seed[rows], turn=turn[rows], x=x[rows], score=score[rows],
        ret=np.array([final[s] for s in seed[rows]]) - score[rows],
        won=np.array([won[s] for s in seed[rows]]),
        games=games, final=final, wonmap=won, endturn=endturn,
    )


def feats38(x):
    c, i, u, l, t = (x / SCALE).T
    return np.column_stack([np.ones(len(x)), c, i, u, l, t, i * i, t * t, c * i, i * t, u * i])


def ridge_fit(X, y):
    A = X.T @ X + RIDGE * np.eye(X.shape[1]) * len(X)
    return np.linalg.solve(A, X.T @ y)


def per_turn_r2(d, tr, te, extra=None):
    """38's value (one ridge model per turn), optionally with extra columns; pooled held-out R^2."""
    pred = np.zeros(te.sum())
    idx_te = np.where(te)[0]
    for t in range(TURNS):
        a, b = tr & (d["turn"] == t), te & (d["turn"] == t)
        if b.sum() == 0:
            continue
        Xa, Xb = feats38(d["x"][a]), feats38(d["x"][b])
        if extra is not None:
            Xa, Xb = np.column_stack([Xa, extra[a]]), np.column_stack([Xb, extra[b]])
        w = ridge_fit(Xa, d["ret"][a])
        pred[np.searchsorted(idx_te, np.where(b)[0])] = Xb @ w
    y = d["ret"][te]
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def zscore_within_turn(d, tr):
    z = np.zeros_like(d["x"])
    stats = {}
    for t in range(TURNS):
        m = d["turn"] == t
        mu, sd = d["x"][m & tr].mean(0), d["x"][m & tr].std(0)
        sd[sd == 0] = 1
        z[m] = (d["x"][m] - mu) / sd
        stats[t] = (mu, sd)
    return z


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = load(src)
    games = d["games"]
    cut = games[int(len(games) * 0.9)]
    tr, te = d["seed"] < cut, d["seed"] >= cut
    res = {"games": int(len(games)), "rows": int(len(d["seed"])), "heldOutGames": int((games >= cut).sum())}
    finals = np.array([d["final"][g] for g in games])
    wins = np.array([d["wonmap"][g] for g in games])
    res["winRate"] = float(wins.mean())
    res["meanFinal"] = float(finals.mean())
    res["completeGames"] = float(np.mean([d["endturn"][g] >= TURNS for g in games]))

    # 1. baseline (38's value) and the supervised ceiling
    res["r2_v38"] = float(per_turn_r2(d, tr, te))
    X = np.column_stack([d["turn"], d["x"]])
    gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=SEED)
    gb.fit(X[tr], d["ret"][tr])
    y = d["ret"][te]
    p = gb.predict(X[te])
    res["r2_gbm"] = float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    # 2. k-means clusters as extra features
    z = zscore_within_turn(d, tr)
    res["kmeans"] = {}
    rng = np.random.default_rng(SEED)
    sub = rng.choice(np.where(tr)[0], size=min(200_000, tr.sum()), replace=False)
    for k in (4, 8, 16, 32):
        km = KMeans(n_clusters=k, n_init=4, random_state=SEED).fit(z[sub])
        lab = km.predict(z)
        onehot = np.eye(k)[lab][:, 1:]
        res["kmeans"][k] = float(per_turn_r2(d, tr, te, onehot))

    # 3. PCA
    pooled = PCA().fit(z[tr])
    res["pca_pooled_evr"] = pooled.explained_variance_ratio_.round(4).tolist()
    res["pca_pooled_pc1"] = dict(zip(COUNTS, pooled.components_[0].round(3).tolist()))
    res["pca_pooled_pc2"] = dict(zip(COUNTS, pooled.components_[1].round(3).tolist()))
    res["pca_turn_pc1_evr"] = {}
    for t in (5, 10, 15, 20, 25, 29):
        m = tr & (d["turn"] == t)
        res["pca_turn_pc1_evr"][t] = float(PCA().fit(z[m]).explained_variance_ratio_[0].round(4))
    # PCA scores as extra features (does a rotation help the linear value? it should not)
    pcs = pooled.transform(z)[:, :2]
    res["r2_v38_plus_pc12"] = float(per_turn_r2(d, tr, te, pcs))
    # trajectories of complete games: 30 turns x 5 counts
    full = [g for g in games if d["endturn"][g] >= TURNS]
    order = np.lexsort((d["turn"], d["seed"]))
    sx, st, ss = d["x"][order], d["turn"][order], d["seed"][order]
    traj, tfinal, twon = [], [], []
    starts = np.searchsorted(ss, full)
    for g, s0 in zip(full, starts):
        blk = sx[s0:s0 + TURNS]
        if len(blk) == TURNS and (st[s0:s0 + TURNS] == np.arange(TURNS)).all() and (ss[s0:s0 + TURNS] == g).all():
            traj.append(blk.ravel())
            tfinal.append(d["final"][g])
            twon.append(d["wonmap"][g])
    traj, tfinal, twon = np.array(traj), np.array(tfinal), np.array(twon)
    tz = (traj - traj.mean(0)) / np.where(traj.std(0) == 0, 1, traj.std(0))
    tp = PCA(n_components=10).fit(tz)
    res["traj_games"] = int(len(traj))
    res["traj_evr"] = tp.explained_variance_ratio_.round(4).tolist()
    ts = tp.transform(tz)[:, :2]
    res["traj_pc1_corr_final"] = float(np.corrcoef(ts[:, 0], tfinal)[0, 1])

    # figure: trajectory PCA coloured by final score
    fig, ax = plt.subplots(figsize=(6, 5))
    k = min(20000, len(ts))
    sc = ax.scatter(ts[:k, 0], ts[:k, 1], c=tfinal[:k], s=2, cmap="viridis", alpha=0.6)
    w = twon[:k] == 1
    ax.scatter(ts[:k][w, 0], ts[:k][w, 1], s=6, facecolors="none", edgecolors="red", linewidths=0.5, label="won")
    fig.colorbar(sc, label="final score")
    ax.set_xlabel(f"PC1 ({tp.explained_variance_ratio_[0]:.0%})")
    ax.set_ylabel(f"PC2 ({tp.explained_variance_ratio_[1]:.0%})")
    ax.set_title("Whole games (30 turns x 5 counts), PCA")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig-trajectory-pca.png", dpi=150)
    plt.close(fig)

    # 4. before a win: turn 30 - N
    res["before_win"] = {}
    gtr = games < cut
    for N in (5, 10, 15, 20, 25):
        t = TURNS - N
        m = d["turn"] == t
        a, b = m & tr, m & te
        yw = d["won"]
        if yw[a].sum() < 20 or yw[b].sum() < 5:
            continue
        diff = (d["x"][a][yw[a] == 1].mean(0) - d["x"][a][yw[a] == 0].mean(0)) / d["x"][a].std(0)
        lr = LogisticRegression(max_iter=1000).fit(z[a], yw[a])
        auc_lr = roc_auc_score(yw[b], lr.predict_proba(z[b])[:, 1])
        centroid = z[a][yw[a] == 1].mean(0)
        cos = (z[b] @ centroid) / (np.linalg.norm(z[b], axis=1) * np.linalg.norm(centroid) + 1e-12)
        auc_cos = roc_auc_score(yw[b], cos)
        # V38 as a win predictor at that turn (the plain value, fitted on returns)
        Xa, Xb = feats38(d["x"][a]), feats38(d["x"][b])
        v = Xb @ ridge_fit(Xa, d["ret"][a]) + d["score"][b]
        auc_v = roc_auc_score(yw[b], v)
        res["before_win"][N] = {
            "turn": t, "wonTrain": int(yw[a].sum()), "wonHeldOut": int(yw[b].sum()),
            "stdDiff": dict(zip(COUNTS, diff.round(3).tolist())),
            "aucLogistic": round(float(auc_lr), 4), "aucCosine": round(float(auc_cos), 4),
            "aucValuePlusScore": round(float(auc_v), 4),
        }
    # cosine similarity to the won centroid at every turn as an extra feature of the value
    cosf = np.zeros(len(z))
    for t in range(TURNS):
        m = d["turn"] == t
        c = z[m & tr & (d["won"] == 1)].mean(0) if (m & tr & (d["won"] == 1)).sum() else np.zeros(5)
        cosf[m] = (z[m] @ c) / (np.linalg.norm(z[m], axis=1) * np.linalg.norm(c) + 1e-12)
    res["r2_v38_plus_cos"] = float(per_turn_r2(d, tr, te, cosf[:, None]))

    # figure: standardised difference won vs rest by turn
    fig, ax = plt.subplots(figsize=(6, 4))
    Ns = sorted(res["before_win"])
    for j, c in enumerate(COUNTS):
        ax.plot([res["before_win"][n]["turn"] for n in Ns], [res["before_win"][n]["stdDiff"][c] for n in Ns], marker="o", label=c)
    ax.set_xlabel("turn")
    ax.set_ylabel("won minus rest (std units)")
    ax.set_title("What won games have that others lack, by turn")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig-before-win.png", dpi=150)
    plt.close(fig)

    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
