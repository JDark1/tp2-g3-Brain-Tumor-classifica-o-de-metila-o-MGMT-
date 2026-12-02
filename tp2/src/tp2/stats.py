"""Métricas, IC por bootstrap de pacientes, DeLong, bootstrap pareado, Holm, subgrupos."""
import numpy as np
import pandas as pd
from scipy import stats as sst
from sklearn.metrics import (roc_auc_score, average_precision_score, balanced_accuracy_score,
                             f1_score, recall_score, accuracy_score)


def safe_auc(y, p):
    """AUC por postos (Mann-Whitney), equivalente a roc_auc_score e ~20x mais rápida (usada no bootstrap)."""
    y = np.asarray(y); n1 = int((y == 1).sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = sst.rankdata(np.asarray(p))
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def choose_threshold(y, p):
    """Limiar que maximiza a acurácia balanceada. USAR SOMENTE NA VALIDAÇÃO."""
    cands = np.unique(np.round(p, 4))
    scores = [balanced_accuracy_score(y, (p >= t).astype(int)) for t in cands]
    return float(cands[int(np.argmax(scores))])


def metrics(y, p, thr=0.5):
    y = np.asarray(y); p = np.asarray(p); yh = (p >= thr).astype(int)
    return {"auc": safe_auc(y, p), "auc_pr": average_precision_score(y, p),
            "bal_acc": balanced_accuracy_score(y, yh), "acc": accuracy_score(y, yh),
            "sens": recall_score(y, yh, pos_label=1, zero_division=0),
            "spec": recall_score(y, yh, pos_label=0, zero_division=0),
            "f1": f1_score(y, yh, zero_division=0), "thr": thr}


def bootstrap_ci(y, P, n_boot=2000, seed=0, alpha=0.05, fn=safe_auc):
    """IC percentil por bootstrap de PACIENTES. P: (n,) ou (n, n_seeds); métrica média sobre sementes."""
    y = np.asarray(y); P = np.asarray(P); P = P.reshape(len(y), -1)
    rng = np.random.default_rng(seed); n = len(y); vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(np.mean([fn(y[i], P[i, s]) for s in range(P.shape[1])]))
    vals = np.array(vals)
    est = np.mean([fn(y, P[:, s]) for s in range(P.shape[1])])
    return est, np.percentile(vals, 100 * alpha / 2), np.percentile(vals, 100 * (1 - alpha / 2))


def paired_bootstrap(y, pa, pb, n_boot=5000, seed=0, fn=safe_auc):
    """Diferença fn(A)-fn(B) com reamostragem pareada de pacientes. Retorna (delta, lo, hi, p_bilateral)."""
    y = np.asarray(y); pa = np.asarray(pa).reshape(len(y), -1); pb = np.asarray(pb).reshape(len(y), -1)
    rng = np.random.default_rng(seed); n = len(y); d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        d.append(np.mean([fn(y[i], pa[i, s]) for s in range(pa.shape[1])]) -
                 np.mean([fn(y[i], pb[i, s]) for s in range(pb.shape[1])]))
    d = np.array(d)
    delta = np.mean([fn(y, pa[:, s]) for s in range(pa.shape[1])]) - np.mean([fn(y, pb[:, s]) for s in range(pb.shape[1])])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return delta, np.percentile(d, 2.5), np.percentile(d, 97.5), min(p, 1.0)


# ------------------------------------------------------------------ DeLong (Sun & Xu, 2014)
def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n); out[j] = t
    return out


def _fast_delong(preds_sorted, m):
    n = preds_sorted.shape[1] - m; k = preds_sorted.shape[0]
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r]); ty[r] = _midrank(neg[r]); tz[r] = _midrank(preds_sorted[r])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_test(y, pa, pb):
    """Teste de DeLong para duas AUCs correlacionadas (mesmos pacientes). Retorna (aucA, aucB, z, p)."""
    y = np.asarray(y).astype(int); order = np.argsort(-y, kind="stable"); m = int(y.sum())
    preds = np.vstack([np.asarray(pa)[order], np.asarray(pb)[order]])
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], z, 2 * sst.norm.sf(abs(z))


def delong_ci(y, p, alpha=0.05):
    y = np.asarray(y).astype(int); order = np.argsort(-y, kind="stable"); m = int(y.sum())
    aucs, cov = _fast_delong(np.asarray(p)[order][None, :], m)
    se = np.sqrt(cov[0, 0]); q = sst.norm.ppf(1 - alpha / 2)
    return aucs[0], max(aucs[0] - q * se, 0), min(aucs[0] + q * se, 1)


def holm(pvals):
    p = np.asarray(pvals, float); n = len(p); order = np.argsort(p); adj = np.empty(n); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (n - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def subgroup_auc(df, by, n_boot=2000, seed=0):
    """df: colunas label, prob e `by`. AUC + IC bootstrap por subgrupo (NaN se um só desfecho)."""
    rows = []
    for g, d in df.groupby(by):
        n1 = int(d["label"].sum()); n0 = len(d) - n1
        if n1 == 0 or n0 == 0:
            rows.append({by: g, "n": len(d), "n_pos": n1, "auc": np.nan, "lo": np.nan, "hi": np.nan}); continue
        a, lo, hi = bootstrap_ci(d["label"].values, d["prob"].values, n_boot=n_boot, seed=seed)
        rows.append({by: g, "n": len(d), "n_pos": n1, "auc": a, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def val_auc_by(R, mask, keys):
    """AUC de VALIDAÇÃO por (modelo, estratégia, aug, canais, sequências, semente) e depois média/dp/contagem por `keys`.
    R = predições (C.load_runs); mask = função R -> série booleana (filtra regime/aug/estratégia). Vazio -> DataFrame vazio."""
    d = R[(R.split == "val") & mask(R)]
    if len(d) == 0:
        return pd.DataFrame(columns=["mean", "std", "count"])
    gk = ["model", "strategy", "aug", "channels", "seqs", "seed"]
    t = pd.DataFrame([{**dict(zip(gk, k)), "val_auc": safe_auc(g.label, g.prob)} for k, g in d.groupby(gk)])
    return t.groupby(keys).val_auc.agg(["mean", "std", "count"]).round(3)
