"""Rank teams by a hand-weighted strength score and test how much the weights matter.

This is not a trained model: the data holds no match outcomes suitable for
learning the weights, so they are chosen by hand and stress-tested below.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("team_features.csv")

# column: (multiplier to bring it to a comparable scale, weight)
PARTS = {
    "ranking_score": (1, 0.20), "qualifier_points": (1, 0.20),
    "form_score": (1, 0.15), "win_rate": (10, 0.15),
    "goals_per_match": (5, 0.10), "avg_world_class": (1, 0.10),
    "avg_form_rating": (1, 0.05), "experience_score": (1, 0.05),
}
values = np.column_stack([df[c] * m for c, (m, _) in PARTS.items()])
weights = np.array([w for _, w in PARTS.values()])

# Vary every weight by up to 50% and count how often each team stays in the top 16
rng = np.random.default_rng(42)
runs = 5000
hits = np.zeros(len(df))
for _ in range(runs):
    w = weights * rng.uniform(0.5, 1.5, len(weights))
    hits[np.argsort(values @ w)[-16:]] += 1
df["top16_stability_pct"] = (hits / runs * 100).round(1)

top = df.nlargest(16, "team_strength_score")
print(top[["team", "team_strength_score", "top16_stability_pct"]].round(1).to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top.team[::-1], top.team_strength_score[::-1])
ax.set_xlabel("Strength score (0-100)")
ax.set_title("Pre-tournament top 16 by hand-weighted strength score")
plt.tight_layout()
plt.savefig("strength_ranking.png", dpi=150)
