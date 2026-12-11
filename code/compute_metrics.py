"""Metrics for the CulminationNLI paper, computed from results/scores and the filtered human judgments.

Main metrics (per run):
  Base    entailment rate for the Base condition (%)
  Match   number of the five effects not significantly different from the human
          effect (95% CI of the paired verb-bootstrap difference includes zero);
          k = number of effects that are positive with a CI excluding zero
  rho_E   Spearman correlation of p(E) with the human entailment rate (500 items)
  Slope   calibration slope: logistic regression of human E judgments on the
          model's log-odds of E (1 = calibrated, <1 = overconfident)
  CE      cross-entropy of the human judgments (bits per judgment) after
          temperature scaling, the temperature fitted leaving one verb out
Secondary (appendix): Gap, EA, JSD, rho_lean, Acc (experimental items only).

Run:  python code/compute_metrics.py   (writes results/metrics/runs.csv and refs.json)
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import spearmanr, binomtest

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[1]
SCORES = REPO / "results" / "scores"
HUMAN = REPO / "data" / "filtered" / "culmination_nli_zh_human_responses.jsonl"
OUT = REPO / "results" / "metrics"
OUT.mkdir(parents=True, exist_ok=True)
LABELS = ["entailment", "contradiction", "unknown"]
RUN = re.compile(r"^(.+)_(en|zh)_(zero-shot|one-shot|few-shot|chain-of-thought)_\d{8}-\d{6}(_\d+)?$")
N_BOOT = 2000
rng = np.random.default_rng(0)

LS = ["Base", "Indef_Base", "In_Base", "In_Indef_Base"]
WS = ["Wan_Base", "Wan_Indef_Base", "In_Wan_Base", "In_Wan_Indef_Base"]
CR = LS + WS
DEF = [c for c in CR if "Indef" not in c]; BARE = [c for c in CR if "Indef" in c]
IN = [c for c in CR if c.startswith("In_")]; NOIN = [c for c in CR if not c.startswith("In_")]
FOR = ["For_Base", "For_Indef_Base"]
CONDS = CR + FOR + ["Done", "Undone"]
EFFECTS = ["Wan", "Done-Wan", "Dur", "Def", "Within"]


def effects(M, col):
    """M: (..., verbs, conditions) entailment rates in %; returns (..., 5) verb-averaged effects."""
    m = lambda A: M[..., [col[a] for a in A]].mean(-1).mean(-1)
    return np.stack([m(WS) - m(LS), m(["Done"]) - m(["Wan_Base"]), m(LS) - m(FOR),
                     m(DEF) - m(BARE), m(IN) - m(NOIN)], -1)


# ---------------- human data
# Rows in order of submission and presentation; the split-half resampling below depends on row order.
h = pd.DataFrame([json.loads(l) for l in open(HUMAN, encoding="utf-8") if l.strip()])
h = h.sort_values(["submission_id", "position"], kind="stable").reset_index(drop=True)
h = h[["id", "target_predicate", "subtype", "label", "unknown_score"]].copy()
h["lab"] = h.label
items = h.groupby("id")[["target_predicate", "subtype"]].first().rename(columns={"target_predicate": "verb"})
ids = items.index
counts = h.groupby("id").lab.value_counts().unstack(fill_value=0).reindex(index=ids, columns=LABELS, fill_value=0)
C = counts.to_numpy(float); n = C.sum(1); H = C / n[:, None]
exp = ~items.subtype.isin(["Done", "Undone"]).to_numpy()
verbs = sorted(items.verb.unique()); vidx = items.verb.map({v: i for i, v in enumerate(verbs)}).to_numpy()
col = {c: j for j, c in enumerate(CONDS)}
cidx = items.subtype.map(col).to_numpy()
top = np.sort(C, 1); tie = top[:, -1] == top[:, -2]; maj = C.argmax(1)
unk = h[h.lab == "unknown"].groupby("id").unknown_score
lean = unk.mean().reindex(ids).to_numpy(); n_unk = unk.count().reindex(ids).fillna(0).to_numpy()
lean_ok = exp & (n_unk >= 2)
X = np.where(exp)[0]
boot = rng.integers(0, len(verbs), (N_BOOT, len(verbs)))


def cell(values):
    M = np.full((len(verbs), len(CONDS)), np.nan); M[vidx, cidx] = values; return M


# ---------------- human effects (pooled, as in the paper) and Gap
cellE = h.assign(E=h.lab.eq("entailment")).groupby(["target_predicate", "subtype"]).E
eS = cellE.sum().unstack().reindex(index=verbs, columns=CONDS).to_numpy(float)
eN = cellE.count().unstack().reindex(index=verbs, columns=CONDS).to_numpy(float)


def pooled(S, N):
    m = lambda A: 100 * S[..., [col[a] for a in A]].sum((-1, -2)) / N[..., [col[a] for a in A]].sum((-1, -2))
    return np.stack([m(WS) - m(LS), m(["Done"]) - m(["Wan_Base"]), m(LS) - m(FOR), m(DEF) - m(BARE), m(IN) - m(NOIN)], -1)


HE = pooled(eS, eN)

HB = pooled(eS[boot], eN[boot])  # (B, 5) human effects on the same verb samples


def ce_curve(lp):
    """lp: (items, 3) log-probs. Returns grid of T and (T, items) cross-entropy in bits on experimental items."""
    Ts = np.exp(np.linspace(np.log(0.05), np.log(300), 240))
    z = lp[X][None] / Ts[:, None, None]
    lq = z - logsumexp(z, -1, keepdims=True)
    return Ts, -(H[X][None] * lq).sum(-1) / np.log(2)


def ce_cv(lp):
    """Leave-one-verb-out temperature: fit T on 49 verbs, score the held-out verb."""
    Ts, ce = ce_curve(lp)
    vx = vidx[X]; tot = np.zeros(len(X))
    allsum = np.stack([ce[:, vx == v].sum(1) for v in range(len(verbs))], 1)  # (T, verbs)
    for v in range(len(verbs)):
        t = np.argmin(allsum.sum(1) - allsum[:, v])
        tot[vx == v] = ce[t, vx == v]
    return tot.mean(), Ts[np.argmin(allsum.sum(1))]


def calib_slope(z):
    """Logistic regression of human E judgments (binomial counts) on z over experimental items."""
    nE = C[X, 0]; nn = n[X]; zz = z[X]

    def nll(p):
        eta = p[0] + p[1] * zz
        return -(nE * -np.logaddexp(0, -eta) + (nn - nE) * -np.logaddexp(0, eta)).sum()

    return minimize(nll, [0.0, 0.1], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000)).x


def score(lp, name):
    lp = lp - logsumexp(lp, 1, keepdims=True)
    P = np.exp(lp)
    pe = P[:, 0]
    z = lp[:, 0] - logsumexp(lp[:, 1:], 1)  # log-odds of entailment
    M = cell(100 * pe)
    eff = effects(M, col)
    beff = effects(M[boot], col)
    lo, hi = np.percentile(beff, [2.5, 97.5], 0)
    rep = (lo > 0)
    dlo, dhi = np.percentile(beff - HB, [2.5, 97.5], 0)  # paired difference model - human
    match = (dlo <= 0) & (dhi >= 0)
    ce, T = ce_cv(lp)
    a, b = calib_slope(z)
    # secondary
    hx, px = H[X], P[X]
    mid = (hx + px) / 2
    kl = lambda p, q: (p * (np.log2(np.clip(p, 1e-300, None)) - np.log2(np.clip(q, 1e-300, None)))).sum(1)
    nt = ~tie & exp
    return dict(name=name, Base=M[:, col["Base"]].mean(), k=int(rep.sum()), match=int(match.sum()),
                rhoE=spearmanr(pe[X], H[X, 0])[0], slope=b, intercept=a, CE=ce, T=T,
                bias=100 * (pe[X] - H[X, 0]).mean(),
                EA=(hx * px).sum(1).mean(), JSD=(0.5 * kl(hx, mid) + 0.5 * kl(px, mid)).mean(),
                rho_lean=spearmanr(pe[lean_ok] / np.clip(pe[lean_ok] + P[lean_ok, 1], 1e-300, None), lean[lean_ok])[0],
                Acc=(P[nt].argmax(1) == maj[nt]).mean(),
                **{e: eff[i] for i, e in enumerate(EFFECTS)}, **{e + "_rep": bool(rep[i]) for i, e in enumerate(EFFECTS)},
                **{e + "_cmp": int(dlo[i] > 0) - int(dhi[i] < 0) for i, e in enumerate(EFFECTS)})


# ---------------- runs
rows = []
for d in sorted(SCORES.iterdir()):
    m = RUN.match(d.name)
    if not m or not (d / "results.jsonl").exists():
        continue
    rec = {}
    for line in open(d / "results.jsonl", encoding="utf-8"):
        r = json.loads(line)
        rec[r["item_id"]] = [r["label_logprobs"][l] for l in LABELS]
    lp = np.array([rec[i] for i in ids], float)
    s = score(lp, d.name)
    s.update(model=m.group(1), lang=m.group(2), pt=m.group(3))
    s["Gap"] = np.abs(np.array([s[e] for e in EFFECTS]) - HE).mean()
    rows.append(s)
    print(f"{m.group(1):40s} {m.group(2)} {m.group(3):17s} k={s['k']} rho={s['rhoE']:.3f} slope={s['slope']:.3f} CE={s['CE']:.3f}", flush=True)
R = pd.DataFrame(rows)
R.to_csv(OUT / "runs.csv", index=False, encoding="utf-8")

# ---------------- reference predictors
ref = {}
# condition mean of the other 49 verbs (leave one verb out)
cm = np.zeros_like(H)
for i in range(len(ids)):
    same = (cidx == cidx[i]) & (vidx != vidx[i])
    cm[i] = C[same].sum(0) / C[same].sum()
cm = np.clip(cm, 1e-6, None); cm /= cm.sum(1, keepdims=True)
s = score(np.log(cm), "cond-mean"); s["Gap"] = np.abs(np.array([s[e] for e in EFFECTS]) - HE).mean(); ref["cond_mean"] = s
uni = score(np.zeros((len(ids), 3)), "uniform"); ref["uniform"] = {k: uni[k] for k in ["Base", "k", "CE", "EA", "JSD"]}
# human: reliability, LOO accuracy on experimental items, effects with CI, split-half Gap floor
hlo, hhi = np.percentile(HB, [2.5, 97.5], 0)
gaps = []
for _ in range(300):
    u = rng.random(len(h)); hh = h.assign(u=u)
    half = (hh.groupby("id").u.rank(method="first") <= hh.groupby("id").u.transform("size") / 2).to_numpy()
    def ps(sub):
        c = sub.assign(E=sub.lab.eq("entailment")).groupby(["target_predicate", "subtype"]).E
        return (c.sum().unstack().reindex(index=verbs, columns=CONDS).fillna(0).to_numpy(float),
                c.count().unstack().reindex(index=verbs, columns=CONDS).fillna(0).to_numpy(float))
    gaps.append(np.abs(pooled(*ps(hh[half])) - pooled(*ps(hh[~half]))).mean())
loo = []
for i in X:
    if tie[i]:
        continue
    for l in range(3):
        for _ in range(int(C[i, l])):
            o = C[i].copy(); o[l] -= 1
            best = np.flatnonzero(o == o.max())
            loo.append((l in best) / len(best))
ref["human"] = dict(effects=HE.tolist(), lo=hlo.tolist(), hi=hhi.tolist(), gap_floor=float(np.mean(gaps) / 2),
                    acc_loo_exp=float(np.mean(loo)), reliability=0.775, ceiling=float(np.sqrt(0.7752)))
# condition-majority rule on experimental non-tied items
rule = {c: np.bincount(maj[(cidx == c) & ~tie], minlength=3).argmax() for c in np.unique(cidx)}
nt = ~tie & exp
ref["rule_acc_exp"] = float(np.mean([maj[i] == rule[cidx[i]] for i in np.where(nt)[0]]))
ref["uniform_gap"] = float(np.abs(HE).mean())
json.dump(ref, open(OUT / "refs.json", "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
print(json.dumps(ref, indent=1, default=float, ensure_ascii=False))
