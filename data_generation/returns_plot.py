import pandas as pd
import matplotlib.pyplot as plt
import os

# ── CONFIG ──────────────────────────────────────────────────────────────────────
csv_path_1 = "data_generation/data/2/greenhouse_varied_dataset.csv"   # only deviation
csv_path_2 = "data_generation/data/3/greenhouse_varied_dataset.csv"   # + timestep penalty
csv_path_3 = "data_generation/data/4/greenhouse_varied_dataset.csv"   # + timestep penalty scaled

plot_dir = "data_generation/last/5/plots"
os.makedirs(plot_dir, exist_ok=True)

# ── LOAD ────────────────────────────────────────────────────────────────────────
dfs = [
    pd.read_csv(csv_path_1),
    pd.read_csv(csv_path_2),
    pd.read_csv(csv_path_3),
]

# ── FUNCTION: normalised return histogram ──────────────────────────────────────
def save_norm_return_hist(df, fname, colour="steelblue", bins=50):
    returns = df.groupby("episode")["reward"].sum()
    norm = (returns - returns.min()) / (returns.max() - returns.min())

    plt.figure(figsize=(8, 6))
    plt.hist(norm, bins=bins, color=colour, edgecolor="black")
    plt.xlabel("Normalised return", fontsize=18)
    plt.ylabel("Number of episodes", fontsize=18)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, fname), dpi=300)
    plt.close()

# ── PLOT & SAVE ────────────────────────────────────────────────────────────────
save_norm_return_hist(dfs[0], "norm_return_dataset_2.png")
save_norm_return_hist(dfs[1], "norm_return_dataset_3.png")
save_norm_return_hist(dfs[2], "norm_return_dataset_4.png")

print("✅ Normalised-return plots saved in:", plot_dir)
