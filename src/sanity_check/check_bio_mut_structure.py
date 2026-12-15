import argparse
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.plt_utils import get_method_colors, get_method_name

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

SUFFIX = "_mut60prd"         # mutant query id = original id + SUFFIX
DHR_DELTA = 150              # DHR reports a distance; DHR_DELTA - d turns it into a similarity

# method -> parameter tag in its result file name (also the lollipop order)
PARAM = {"blastp": "_blosum62_Q11R1", "diamond": "_blosum62_Q11R1", "mmseq2": "", "psiblast": "",
         "hhblits": "", "near": "", "dctdomain": "", "dhr": "", "plm": "", "tmvec": ""}
# scatter-figure order; the 2x4 grids show the first eight
SCATTER = ["plm", "tmvec", "dctdomain", "dhr", "near", "psiblast", "hhblits", "blastp", "diamond", "mmseq2"]


# ---------------------------------------------------------------- homologous pairs
def construct_homo_pairs(pairs_dir):
    """Every (query, target) homolog pair with TM-score and identity known for both arms.

    The pickles are {qid: {tid: value}}; only SCOP family/superfamily pairs were measured,
    so every pair here is a true homolog.
    """
    def load(name):
        with open(os.path.join(pairs_dir, f"{name}.pkl"), "rb") as f:
            return pickle.load(f)

    tm_orig, id_orig = load("homo_tmalign_origin"), load("homo_seqid_origin")
    tm_mut, id_mut = load("homo_tmalign_mutrosetta"), load("homo_seqid_mutrosetta")

    rows = []
    for q, targets in tm_orig.items():
        q_mut = q + SUFFIX
        for t, tm_o in targets.items():
            if t == q:
                continue
            tm_m = tm_mut.get(q_mut, {}).get(t)
            i_o = id_orig.get(q, {}).get(t)
            i_m = id_mut.get(q_mut, {}).get(t)
            if tm_m is None or i_o is None or i_m is None:
                continue
            rows.append({"qid": q, "tid": t, "tm_orig": tm_o, "tm_mut": tm_m, "id_orig": i_o, "id_mut": i_m})
    pairs = pd.DataFrame(rows)
    pairs["delta_I"] = pairs["id_orig"] - pairs["id_mut"]      # sequence identity lost by the redesign
    print(f"homologous pairs: {len(pairs):,} over {pairs['qid'].nunique()} queries")
    return pairs


# ---------------------------------------------------------------- similarity scores
def build_urls(dt, hit=15177):
    prefix = f"../data/parsed_result/result_{dt}"
    url_origin = f"{prefix}_astral_originrosetta_to_astral{PARAM[dt]}_hit{hit}.txt"
    url_mut = f"{prefix}_astral_mutrosetta_to_astral{PARAM[dt]}_hit{hit}.txt"
    assert os.path.exists(url_origin) and os.path.exists(url_mut), f"missing parsed results for {dt}"
    return url_origin, url_mut


def load_homolog_scores(url, dt):
    """Scores of homologous hits (homo_type 1 = superfamily, 2 = family), keyed by original qid."""
    df = pd.read_csv(url, sep="\t", usecols=["qid", "tid", "score", "homo_type", "rank"])
    df = df[df["homo_type"].isin([1, 2])]
    df["qid"] = df["qid"].str.removesuffix(SUFFIX)
    df = df.drop_duplicates(["qid", "tid"])
    if dt == "dhr":
        df["score"] = DHR_DELTA - df["score"]
    return df[["qid", "tid", "score", "rank"]]


def homologs_above_fp(url_origin, n_fp_list):
    """For each N: homologous (qid, tid) ranked above the query's N-th false positive.

    Ranks come from the ORIGINAL search only, so the same pairs are compared before and
    after mutation. A false positive is a non-homolog (homo_type -1); fold-level hits (0)
    and self-hits are ignored.
    """
    a = pd.read_csv(url_origin, sep="\t", usecols=["qid", "tid", "homo_type", "rank"])
    a = a[a["homo_type"].isin([-1, 1, 2]) & (a["qid"] != a["tid"])]
    a = a.sort_values(["qid", "rank"])
    is_fp = (a["homo_type"] == -1).astype(int)
    fp_above = is_fp.groupby(a["qid"]).cumsum() - is_fp
    hom = a["homo_type"] > 0
    return {N: a.loc[hom & (fp_above < N), ["qid", "tid"]].drop_duplicates() for N in n_fp_list}


def extract_similarity_scores(url_origin, url_mut, dt, pairs, save_path, n_fp_list=(1, 10)):
    """One row per homologous pair found in both searches; cached as score_<dt>.pkl."""
    save_url = os.path.join(save_path, f"score_{dt}.pkl")
    if os.path.exists(save_url):
        with open(save_url, "rb") as f:
            table = pickle.load(f)
        if all(f"in_fp{N}" in table for N in n_fp_list):
            return table

    s_o = load_homolog_scores(url_origin, dt).rename(columns={"score": "S_orig", "rank": "rank_orig"})
    s_m = load_homolog_scores(url_mut, dt).rename(columns={"score": "S_mut", "rank": "rank_mut"})
    table = pairs.merge(s_o, on=["qid", "tid"]).merge(s_m, on=["qid", "tid"])

    keeps = homologs_above_fp(url_origin, n_fp_list)
    idx = table.set_index(["qid", "tid"]).index
    for N in n_fp_list:
        table[f"in_fp{N}"] = idx.isin(keeps[N].set_index(["qid", "tid"]).index)

    with open(save_url, "wb") as f:
        pickle.dump(table, f)
    return table


# ---------------------------------------------------------------- metric
def avg_norm_dist(tables, fp_n):
    rows = []
    for dt, full in tables.items():
        # NOTE: for DHR, S_orig is already DHR_DELTA - distance, so DHR_DELTA - S_orig is the
        # raw distance; DHR is scaled by its 99th-percentile distance, the other methods by
        # their 99th-percentile score. This reproduces the manuscript figure.
        ruler = (DHR_DELTA - full["S_orig"]) if dt == "dhr" else full["S_orig"]
        scale = np.quantile(ruler, 0.99)
        t = full[full[f"in_fp{fp_n}"]]
        d = np.abs(t["S_mut"].to_numpy() - t["S_orig"].to_numpy()) / np.sqrt(2) / scale
        rows.append({"data_type": dt, "n": len(t), "n_all": len(full), "avg_norm_dist": d.mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def plt_lollipop(res, fp_n, save_dir):
    colors = get_method_colors(list(res["data_type"]))
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(res))
    for i in range(len(res)):
        v = res.loc[i, "avg_norm_dist"]
        ax.plot([x[i], x[i]], [0, v], color=colors[i], alpha=0.7)
        ax.scatter(x[i], v, color=colors[i], s=100, marker="o", zorder=3)
    ax.axhline(0, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([get_method_name(m) for m in res["data_type"]], rotation=30, ha="right")
    ax.set_ylabel("Normalized Distance")
    ax.set_title(f"Normalized distance (no weights) to y=x, homolog hits above FP #{fp_n}", fontweight="bold")
    for side in ax.spines.values():
        side.set_linewidth(1.5)
    fig.savefig(os.path.join(save_dir, f"lollipop_avg_norm_dist_fp{fp_n}.pdf"), bbox_inches="tight")
    plt.close(fig)


def _panel(ax, df, x, y, c, cmap, diagonal=False, vmin=None, vmax=None):
    """Hexbin of y vs x coloured by the mean of c; axes clipped to the 0.5-99.5 percentiles,
    bins with fewer than 10 pairs hidden."""
    lo_x, hi_x = np.percentile(df[x], [0.5, 99.5])
    lo_y, hi_y = np.percentile(df[y], [0.5, 99.5])
    if diagonal:
        lo_x = lo_y = min(lo_x, lo_y)
        hi_x = hi_y = max(hi_x, hi_y)
    hb = ax.hexbin(df[x], df[y], C=df[c], reduce_C_function=np.mean, gridsize=50, mincnt=10, cmap=cmap,
                   extent=(lo_x, hi_x, lo_y, hi_y), vmin=vmin, vmax=vmax, rasterized=True)
    if diagonal:
        ax.plot([lo_x, hi_x], [lo_y, hi_y], color="grey", linestyle="--", lw=1.5, alpha=0.7)
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(lo_y, hi_y)
    return hb


def plt_score_scatter(tables, fp_n, save_dir):
    tabs = {m: tables[m][tables[m][f"in_fp{fp_n}"]].reset_index(drop=True) for m in SCATTER}

    def per_method(x, y, c, xlabel, ylabel, clabel, cmap, fname, diagonal=False, vmin=None, vmax=None):
        for m in SCATTER:
            fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
            hb = _panel(ax, tabs[m], x, y, c, cmap, diagonal, vmin, vmax)
            ax.set_box_aspect(1)
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_linewidth(1.2)
            ax.set_title(get_method_name(m), fontweight="bold")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            fig.colorbar(hb, ax=ax, label=clabel, fraction=0.046, pad=0.04)
            fig.savefig(os.path.join(save_dir, f"{fname}_{m}.pdf"), bbox_inches="tight")
            plt.close(fig)

    def grid(x, y, c, xlabel, ylabel, clabel, cmap, fname, diagonal=False, vmin=None, vmax=None):
        shared = vmin is not None
        fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
        for ax, m in zip(axes.flat, SCATTER):
            hb = _panel(ax, tabs[m], x, y, c, cmap, diagonal, vmin, vmax)
            ax.set_title(get_method_name(m), loc="left", fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            if not shared:
                fig.colorbar(hb, ax=ax, label=clabel)
        for ax in axes[1]:
            ax.set_xlabel(xlabel)
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        if shared:
            fig.colorbar(hb, ax=axes, label=clabel, shrink=0.8)
        fig.suptitle(f"Score before vs after mutation (up to {fp_n} false discovery)", fontweight="bold")
        fig.savefig(os.path.join(save_dir, f"{fname}.pdf"), bbox_inches="tight")
        plt.close(fig)

    per_method("S_mut", "S_orig", "delta_I", "S(Q̃, T)", "S(Q, T)", "ΔI  sequence identity lost",
               "RdBu", "fig1_scores_by_deltaI", diagonal=True, vmin=-0.04, vmax=0.04)
    grid("S_mut", "S_orig", "delta_I", "S(Q̃, T)", "S(Q, T)", "ΔI  sequence identity lost",
         "RdBu", "fig1_scores_by_deltaI", diagonal=True, vmin=-0.04, vmax=0.04)
    grid("S_mut", "S_orig", "tm_orig", "S(Q̃, T)", "S(Q, T)", "TM(Q, T)",
         "PuBu", "fig2_scores_by_tm", diagonal=True, vmin=0.3, vmax=0.9)
    grid("tm_orig", "S_orig", "S_mut", "TM(Q, T)", "S(Q, T)", "S(Q̃, T)", "YlGn", "fig3_orig_score_vs_tm")
    grid("tm_mut", "S_mut", "S_orig", "TM(Q̃, T)", "S(Q̃, T)", "S(Q, T)", "YlGn", "fig4_mut_score_vs_tm")


def main():
    ap = argparse.ArgumentParser(description="Experiment 2: structure consistency")
    ap.add_argument("--fp", type=int, default=1, help="keep homologs ranked above the N-th false positive")
    ap.add_argument("--pairs-dir", default="../data/db/tmp",
                    help="the four homo_{tmalign,seqid}_{origin,mutrosetta}.pkl tables "
                         "(Zenodo db archive, or rebuilt by utils/pair_scores.py)")
    a = ap.parse_args()

    data_type = list(PARAM)
    save_dir = "../results/check_bio_structure"
    data_dir = os.path.join(save_dir, "data")
    scatter_dir = os.path.join(save_dir, f"fp{a.fp}")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(scatter_dir, exist_ok=True)

    pairs = construct_homo_pairs(a.pairs_dir)

    tables = {}
    for dt in data_type:
        url_origin, url_mut = build_urls(dt)
        t = extract_similarity_scores(url_origin, url_mut, dt, pairs, data_dir, tuple(sorted({1, 10, a.fp})))
        tables[dt] = t
        print(f"  {dt:10} queries {t['qid'].nunique():4d}  pairs {len(t):,}  up to FP{a.fp} {t[f'in_fp{a.fp}'].sum():,}")

    res = avg_norm_dist(tables, a.fp)
    res.to_csv(os.path.join(data_dir, f"avg_norm_dist_fp{a.fp}.csv"), index=False)
    res[["data_type", "avg_norm_dist"]].to_csv(os.path.join(data_dir, "metrics.csv"), index=False)
    print(res.round(4).to_string(index=False))

    plt_lollipop(res, a.fp, save_dir)
    plt_score_scatter(tables, a.fp, scatter_dir)


if __name__ == "__main__":
    main()


