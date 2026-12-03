"""How often does cheatcheck raise an alarm on data with no shortcut at all?

Labels are shuffled at random, so no word and no partial input can predict them. Every flag is a false alarm.
Run:  python benchmarks/false_alarms.py
"""

import numpy as np

import cheatcheck as cc

N_DATASETS = 100
words_alarm = shortcut_alarm = 0
for seed in range(N_DATASETS):
    df = cc.make_example(3000, seed=1000 + seed)
    df["label"] = np.random.default_rng(seed).permutation(df["label"].to_numpy())
    r = cc.scan(df, text=["premise", "hypothesis"])
    words_alarm += not r.words.empty
    shortcut_alarm += bool(r.baselines.shortcut.any())
print(f"{N_DATASETS} shuffled datasets of 3,000 pairs")
print(f"datasets with any giveaway word flagged: {words_alarm}")
print(f"datasets with any shortcut flagged:      {shortcut_alarm}")
