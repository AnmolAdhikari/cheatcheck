"""cheatcheck on real NLI data: a public 1,000-pair sample of SNLI.

The sample is downloaded from the TextFooler repository (Jin et al., 2020), which redistributes SNLI
(Bowman et al., 2015; CC BY-SA 4.0). Nothing is stored in this repository.

Run:  python examples/snli_sample.py
"""

import pandas as pd

import cheatcheck as cc

URL = "https://raw.githubusercontent.com/jind11/TextFooler/master/data/snli"

df = pd.read_csv(URL, sep="\t", header=None, names=["label", "premise", "hypothesis"], quoting=3)
report = cc.scan(df, text=["premise", "hypothesis"], min_count=10)
print(report)
print()
for h in report.examples("for", field="hypothesis", n=3, label="neutral").hypothesis:
    print("neutral:", h)
