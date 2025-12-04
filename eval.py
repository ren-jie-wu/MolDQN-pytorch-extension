import os
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import Draw, AllChem
from rdkit import DataStructs

import hyp
from utils import qed_sa_reward

fingerprint_radius = hyp.fingerprint_radius
fingerprint_length = hyp.fingerprint_length
RUN_DIRS = None


def get_latest_run_dirs(results_root, n_runs):
    """
    Get the latest n_runs run directories from the results root. 
    The directory names under the results root should be the timestamps of the runs.
    """
    run_dirs = [d for d in glob.glob(os.path.join(results_root, "*")) if os.path.isdir(d) and "archived" not in os.path.basename(d)]
    if not run_dirs:
        raise ValueError(f"No run directories found under {results_root}")
    run_dirs = sorted(run_dirs)
    return run_dirs[-n_runs:]


def plot_episode_reward_with_band(run_dirs, plots_root):
    """
    Plot the episode reward with a band. 
    `run_dirs` is a list of run directories with `episode_reward.csv` files. 
    `plots_root` is the root directory to save the plots.
    """
    dfs = []
    labels = []

    for d in run_dirs:
        csv_path = os.path.join(d, f"episode_reward.csv")
        if not os.path.exists(csv_path):
            print(f"[WARN] {csv_path} not found, skip.")
            continue
        df = pd.read_csv(csv_path)
        df = df.sort_values("step")
        dfs.append(df)
        labels.append(os.path.basename(d))

    if not dfs:
        print("[WARN] No reward csv found, skip reward plot.")
        return

    min_len = min(len(df) for df in dfs)
    steps = dfs[0]["step"].values[:min_len]
    values = np.stack([df["value"].values[:min_len] for df in dfs], axis=0)

    mean = values.mean(axis=0)
    std = values.std(axis=0)

    plt.figure(figsize=(6, 4))

    for df, label in zip(dfs, labels):
        plt.plot(steps, df["value"].values[:min_len], alpha=0.3, linewidth=1.0, label=label)


    plt.plot(steps, mean, linewidth=2.0, label="mean")
    plt.fill_between(steps, mean - std, mean + std, alpha=0.2, label="±1 std")

    plt.xlabel("Episode")
    plt.ylabel("Final reward")
    plt.title(f"Episode reward over episodes ({len(run_dirs)} runs)")
    plt.legend(fontsize=6)
    plt.tight_layout()

    os.makedirs(plots_root, exist_ok=True)
    out_path = os.path.join(plots_root, f"episode_reward_{len(run_dirs)}runs.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved reward curve plot to {out_path}")


# def plot_final_reward_hist(run_dirs, plots_root, K=50, num_bins=20):
#     all_tail_values = []
#     per_run_tail = []
#     labels = []

#     for d in run_dirs:
#         csv_path = os.path.join(d, f"episode_reward.csv")
#         if not os.path.exists(csv_path):
#             print(f"[WARN] {csv_path} not found, skip.")
#             continue
#         df = pd.read_csv(csv_path).sort_values("step")
#         tail = df["value"].tail(K).values
#         if len(tail) == 0:
#             continue
#         per_run_tail.append(tail)
#         all_tail_values.append(tail)
#         labels.append(os.path.basename(d))

#     if not all_tail_values:
#         print("[WARN] No tail rewards found, skip histogram.")
#         return

#     all_tail_values_flat = np.concatenate(all_tail_values)

#     bins = np.histogram_bin_edges(all_tail_values_flat, bins=num_bins)

#     plt.figure(figsize=(6, 4))
#     for tail, label in zip(per_run_tail, labels):
#         plt.hist(tail, bins=bins, alpha=0.4, density=True, label=label, histtype="stepfilled")

#     plt.xlabel("Final reward (last K episodes)")
#     plt.ylabel("Density")
#     plt.title(f"Final reward distribution (last {K} episodes)")
#     plt.legend(fontsize=6)
#     plt.tight_layout()

#     os.makedirs(plots_root, exist_ok=True)
#     out_path = os.path.join(plots_root, f"final_reward_hist_last{K}_runs{len(per_run_tail)}.png")
#     plt.savefig(out_path, dpi=300)
#     plt.close()
#     print(f"[INFO] Saved reward histogram to {out_path}")


def plot_first_last_reward_hist(run_dirs, plots_root, K=50, num_bins=20):
    """
    Plot the first and last K episode rewards.
    `run_dirs` is a list of run directories with `episode_reward.csv` files. 
    `plots_root` is the root directory to save the plots.
    `K` is the number of episodes to consider.
    `num_bins` is the number of bins to use for the histogram.
    """
    first_vals_per_run = []
    last_vals_per_run = []
    labels = []

    for d in run_dirs:
        csv_path = os.path.join(d, "episode_reward.csv")
        if not os.path.exists(csv_path):
            print(f"[WARN] {csv_path} not found, skip.")
            continue

        df = pd.read_csv(csv_path).sort_values("step")
        vals = df["value"].values
        if len(vals) == 0:
            continue

        first = vals[:K]
        last = vals[-K:] if len(vals) >= K else vals
        first_vals_per_run.append(first)
        last_vals_per_run.append(last)
        labels.append(os.path.basename(d))

    if not first_vals_per_run:
        print("[WARN] No rewards found, skip first/last hist.")
        return


    all_for_bins = np.concatenate(first_vals_per_run + last_vals_per_run)
    bins = np.histogram_bin_edges(all_for_bins, bins=num_bins)

    os.makedirs(plots_root, exist_ok=True)


    plt.figure(figsize=(6, 4))
    for first, label in zip(first_vals_per_run, labels):
        plt.hist(first, bins=bins, alpha=0.4, density=True,
                 label=label, histtype="stepfilled")

    plt.xlabel("Final reward (first K episodes)")
    plt.ylabel("Density")
    plt.title(f"Final reward distribution (first {K} episodes)")
    plt.legend(fontsize=6)
    plt.xlim(bins[0], bins[-1])
    plt.tight_layout()

    out_path_first = os.path.join(
        plots_root, f"final_reward_hist_first{K}episodes_{len(first_vals_per_run)}runs.png"
    )
    plt.savefig(out_path_first, dpi=300)
    plt.close()
    print(f"[INFO] Saved first-K reward histogram to {out_path_first}")


    plt.figure(figsize=(6, 4))
    for last, label in zip(last_vals_per_run, labels):
        plt.hist(last, bins=bins, alpha=0.4, density=True,
                 label=label, histtype="stepfilled")

    plt.xlabel("Final reward (last K episodes)")
    plt.ylabel("Density")
    plt.title(f"Final reward distribution (last {K} episodes)")
    plt.legend(fontsize=6)
    plt.xlim(bins[0], bins[-1])
    plt.tight_layout()

    out_path_last = os.path.join(
        plots_root, f"final_reward_hist_last{K}episodes_{len(last_vals_per_run)}runs.png"
    )
    plt.savefig(out_path_last, dpi=300)
    plt.close()
    print(f"[INFO] Saved last-K reward histogram (same x range) to {out_path_last}")


def compute_diversity(smiles_list, radius=3, n_bits=2048):
    """
    Compute the diversity of a list of SMILES strings. The diversity is calculated as 
    1 - the mean similarity between all pairs of molecules in the list.
    `smiles_list` is a list of SMILES strings.
    `radius` is the radius to use for the Morgan fingerprint. Default is 3.
    `n_bits` is the number of bits to use for the Morgan fingerprint. Default is 2048.
    """
    mols = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            mols.append(m)
    if len(mols) < 2:
        return np.nan

    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits) for m in mols]
    sims = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sims.append(DataStructs.FingerprintSimilarity(fps[i], fps[j]))
    if not sims:
        return np.nan
    mean_sim = float(np.mean(sims))
    diversity = 1.0 - mean_sim
    return diversity


def plot_mols_and_diversity(run_dirs, plots_root, K=50, max_mols_to_draw=50):
    """
    Plot the molecules and the diversity of the last K episodes.
    `run_dirs` is a list of run directories with `episode_smiles.csv` files. 
    `plots_root` is the root directory to save the plots.
    `K` is the number of episodes to consider.
    `max_mols_to_draw` is the maximum number of molecules to draw. Default is 20.
    """
    os.makedirs(plots_root, exist_ok=True)
    diversity_scores = []

    for d in run_dirs:
        run_id = os.path.basename(d)
        csv_path = os.path.join(d, "episode_smiles.csv")
        if not os.path.exists(csv_path):
            print(f"[WARN] {csv_path} not found, skip mol visualization for {run_id}.")
            continue

        df = pd.read_csv(csv_path).sort_values("step")
        tail = df.tail(K)
        smiles = tail["value"].tolist()
        episodes = tail["step"].tolist()

        div_score = compute_diversity(smiles, radius=fingerprint_radius, n_bits=fingerprint_length)
        diversity_scores.append(div_score)

        pick_smiles = np.random.choice(smiles, max_mols_to_draw, replace=False)
        mols = [Chem.MolFromSmiles(s) for s in pick_smiles]

        if len(mols) == 0:
            continue

        img = Draw.MolsToGridImage(mols, molsPerRow=5, subImgSize=(250, 250))

        plt.figure()
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"Run {run_id}, last {len(smiles)} episodes\nDiversity={div_score:.3f}")
        plt.tight_layout()

        out_path = os.path.join(plots_root, f"mols_{run_id}_last{K}.png")
        plt.savefig(out_path, dpi=300)
        plt.close()

    if diversity_scores:
        mean_div = float(np.nanmean(diversity_scores))
        std_div = float(np.nanstd(diversity_scores))
        summary_path = os.path.join(plots_root, "diversity_summary.txt")
        with open(summary_path, "w") as f:
            f.write(f"Runs: {[os.path.basename(d) for d in run_dirs]}\n")
            f.write(f"Diversity scores: {diversity_scores}\n")
            f.write(f"Mean diversity (last K episodes): {mean_div:.4f} ± {std_div:.4f}\n")
        print(f"[INFO] Diversity summary saved to {summary_path}")


def plot_unique_counts(run_dirs, plots_root):
    """
    Plot the unique counts of the last K episodes.
    `run_dirs` is a list of run directories with `episode_unique.csv` files. 
    `plots_root` is the root directory to save the plots.
    """
    plt.figure(figsize=(6, 4))

    any_data = False
    for d in run_dirs:
        csv_path = os.path.join(d, "episode_unique.csv")
        if not os.path.exists(csv_path):
            print(f"[WARN] {csv_path} not found, skip.")
            continue
        df = pd.read_csv(csv_path).sort_values("step")
        plt.plot(df["step"], df["value"], label=os.path.basename(d))
        any_data = True

    if not any_data:
        print("[WARN] No unique.csv found, skip unique plot.")
        plt.close()
        return

    plt.xlabel("Episode")
    plt.ylabel("# unique final SMILES")
    plt.title("Growth of unique final molecules")
    plt.legend(fontsize=6)
    plt.tight_layout()

    os.makedirs(plots_root, exist_ok=True)
    out_path = os.path.join(plots_root, f"unique_final_smiles_last{len(run_dirs)}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved unique count plot to {out_path}")


def plot_topK_global_qed_sa(run_dirs, plots_root, topK=50):
    """
    从所有 runs 的 episode_smiles.csv 中收集所有 final SMILES，
    调用 utils.qed_sa_reward(Chem.MolFromSmiles(smiles)) 重新打分，
    取分数最高的前 topK 个画 rank–score 散点图，并保存一个 csv。
    （这里默认按 SMILES 去重：同一个分子只算一次）
    """
    all_mols = {}  # smiles -> dict(score, run_id, episode)

    for d in run_dirs:
        run_id = os.path.basename(d)
        csv_path = os.path.join(d, "episode_smiles.csv")
        if not os.path.exists(csv_path):
            print(f"[WARN] {csv_path} not found, skip for global topK: {run_id}")
            continue

        df = pd.read_csv(csv_path).sort_values("step")
        for _, row in df.iterrows():
            smiles = row["value"]
            episode = int(row["step"])
            if smiles in all_mols:
                # 已经有这个 SMILES 了，跳过（同一分子 score 一样）
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            try:
                score = qed_sa_reward(mol)
            except Exception as e:
                print(f"[WARN] Failed to compute qed_sa_reward for {smiles}: {e}")
                continue

            all_mols[smiles] = {
                "score": float(score),
                "run_id": run_id,
                "episode": episode,
            }

    if not all_mols:
        print("[WARN] No molecules collected for global topK, skip.")
        return

    # 按 score 从大到小排序
    items = sorted(all_mols.items(), key=lambda x: x[1]["score"], reverse=True)
    top_items = items[:topK]

    ranks = np.arange(1, len(top_items) + 1)
    scores = [it[1]["score"] for it in top_items]

    plt.figure(figsize=(6, 4))
    plt.scatter(ranks, scores)
    plt.plot(ranks, scores, alpha=0.5)  # 连成折线更直观一些（可删）

    plt.xlabel("Rank (1 = best)")
    plt.ylabel("qed_sa_reward")
    plt.title(f"Top {len(top_items)} molecules across all runs")
    plt.xticks(ranks) if len(top_items) <= 20 else None
    plt.tight_layout()

    os.makedirs(plots_root, exist_ok=True)
    out_path = os.path.join(plots_root, f"top{len(top_items)}_global_qed_sa_scatter.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved global top-K qed_sa scatter to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=str, default="./Results/runs")
    parser.add_argument("--plots_root", type=str, default="./Results/plots")
    parser.add_argument("--n_runs", type=int, default=5, help="latest n_runs runs to plot")
    parser.add_argument("--K", type=int, default=50, help="last K episodes for distribution / diversity analysis")
    args = parser.parse_args()

    os.makedirs(args.plots_root, exist_ok=True)

    run_dirs = get_latest_run_dirs(args.results_root, args.n_runs) if RUN_DIRS is None else RUN_DIRS
    print("[INFO] Using runs:", [os.path.basename(d) for d in run_dirs])

    plot_episode_reward_with_band(run_dirs, args.plots_root)
    # plot_final_reward_hist(run_dirs, args.plots_root, K=args.K)
    plot_first_last_reward_hist(run_dirs, args.plots_root, K=args.K)
    plot_unique_counts(run_dirs, args.plots_root)
    plot_mols_and_diversity(run_dirs, args.plots_root, K=args.K)
    plot_topK_global_qed_sa(run_dirs, args.plots_root, topK=args.K)