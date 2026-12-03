import numpy as np
import pandas as pd
import pytest

import cheatcheck as cc
from cheatcheck.__main__ import main
from cheatcheck._stats import bh_qvalues, wilson


@pytest.fixture(scope="module")
def planted():
    return cc.scan(cc.make_example(3000, seed=0), text=["premise", "hypothesis"])


# --------------------------------------------------------------- tokenizer
def test_tokenizer_keeps_devanagari_words_whole():
    assert cc.tokenize("मलाई नेपाली मन पर्छ।") == ["मलाई", "नेपाली", "मन", "पर्छ", "।"]


def test_tokenizer_lowercases_and_splits_punctuation():
    assert cc.tokenize("Nobody is SLEEPING!") == ["nobody", "is", "sleeping", "!"]


def test_tokenizer_other_scripts_and_missing():
    assert cc.tokenize("দেখা ভাষা") == ["দেখা", "ভাষা"]
    assert cc.tokenize("naïve café") == ["naïve", "café"]
    assert cc.tokenize(None) == []
    assert cc.tokenize(float("nan")) == []


def test_tokenizer_normalises_decomposed_accents():
    decomposed = "café"
    assert cc.tokenize(decomposed) == ["café"]


# ------------------------------------------------------------- planted data
def test_planted_hypothesis_shortcut_found(planted):
    b = planted.baselines.set_index("baseline")
    assert b.loc["hypothesis alone", "shortcut"]
    assert not b.loc["premise alone", "shortcut"]
    assert b.loc["hypothesis alone", "accuracy"] > 0.5


def test_planted_length_shortcut_found(planted):
    b = planted.baselines.set_index("baseline")
    assert b.loc["length alone", "shortcut"]


def test_planted_giveaway_words_found(planted):
    w = planted.words
    contra = set(w[(w.label == "contradiction") & (w.field == "hypothesis")].term)
    assert {"nobody", "never", "not"} <= contra
    neutral = set(w[w.label == "neutral"].term)
    assert {"because", "bored"} <= neutral
    assert not (w.field == "premise").any()


def test_phrases_are_grouped_and_ordered(planted):
    text = planted.summary()
    assert "'because they are bored'" in text
    assert "Verdict: a model can score" in text


def test_examples_returns_rows_with_the_word(planted):
    ex = planted.examples("nobody", field="hypothesis", n=4)
    assert len(ex) == 4
    assert ex.hypothesis.str.lower().str.contains("nobody").all()
    only = planted.examples("nobody", field="hypothesis", n=50, label="contradiction")
    assert (only.label == "contradiction").all()
    with pytest.raises(KeyError):
        planted.examples("zebra", field="hypothesis")


def test_reference_view_is_not_tested(planted):
    ref = planted.baselines[planted.baselines.reference]
    assert len(ref) == 1
    assert not ref.shortcut.any()


# ----------------------------------------------------------------- no false alarms
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_clean_data_raises_no_alarm(seed):
    r = cc.scan(cc.make_example(3000, seed=seed, shortcuts=False), text=["premise", "hypothesis"])
    assert r.words.empty
    assert not r.baselines.shortcut.any()
    assert "no shortcut found" in r.verdict()


@pytest.mark.parametrize("seed", [4, 5])
def test_shuffled_labels_raise_no_alarm(seed):
    df = cc.make_example(3000, seed=seed)
    df["label"] = np.random.default_rng(seed).permutation(df["label"].to_numpy())
    r = cc.scan(df, text=["premise", "hypothesis"])
    assert r.words.empty
    assert not r.baselines.shortcut.any()


# ------------------------------------------------------------------ inputs
def test_single_text_column_and_dict_input():
    df = cc.make_example(1500, seed=7)
    r = cc.scan(df.to_dict(orient="list"), text="hypothesis")
    assert r.fields == ["hypothesis"]
    assert "hypothesis, bag of words" in set(r.baselines.baseline)
    assert "hypothesis alone" not in set(r.baselines.baseline)


def test_drop_labels_and_missing_labels():
    df = cc.make_example(1500, seed=8)
    df.loc[:9, "label"] = "-"
    df.loc[10:19, "label"] = None
    r = cc.scan(df, text=["premise", "hypothesis"], drop_labels=["-"])
    assert r.n == 1480
    assert set(r.labels) == {"entailment", "neutral", "contradiction"}


def test_bad_inputs():
    df = cc.make_example(200, seed=9)
    with pytest.raises(KeyError):
        cc.scan(df, text="nope")
    with pytest.raises(ValueError):
        cc.scan(df.assign(label="x"), text="hypothesis")


def test_bigrams_option_adds_phrases():
    r = cc.scan(cc.make_example(3000, seed=0), text="hypothesis", ngram_range=(1, 2))
    assert any(" " in t for t in r.all_words.term)


def test_custom_tokenizer():
    r = cc.scan(cc.make_example(1500, seed=0), text="hypothesis", tokenizer=lambda s: s.lower().split())
    assert "nobody" in set(r.all_words.term)


def test_nepali_giveaway_word():
    rng = np.random.default_rng(0)
    pos = ["यो फिल्म राम्रो छ", "खाना धेरै मिठो छ", "म खुसी छु", "सेवा राम्रो थियो"]
    neg = ["यो फिल्म नराम्रो छ", "खाना मिठो थिएन", "म दुखी छु", "सेवा नराम्रो थियो"]
    rows = [(rng.choice(pos), "positive") for _ in range(300)] + [(rng.choice(neg), "negative") for _ in range(300)]
    df = pd.DataFrame(rows, columns=["text", "label"])
    r = cc.scan(df, text="text")
    assert "नराम्रो" in set(r.words.term)  # whole word, not broken into pieces


# --------------------------------------------------------------- statistics
def test_bh_matches_known_values():
    q = bh_qvalues([0.01, 0.04, 0.03, 0.2])
    # sorted p: .01 .03 .04 .2 -> raw .04 .06 .0533 .2 -> step-down minimum .04 .0533 .0533 .2
    np.testing.assert_allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.2], rtol=1e-12)


def test_wilson_interval_contains_estimate():
    lo, hi = wilson(30, 100)
    assert lo < 0.3 < hi
    assert round(lo, 3) == 0.219 and round(hi, 3) == 0.396


# -------------------------------------------------------------------- output
def test_html_and_frame(planted):
    assert planted._repr_html_().startswith("<pre>")
    assert planted.to_frame().shape[0] == len(planted.words)


def test_plot(planted):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    fig = planted.plot()
    assert len(fig.axes) == 2


def test_cli(tmp_path, capsys):
    path = tmp_path / "nli.csv"
    cc.make_example(1500, seed=0).to_csv(path, index=False)
    out_csv = tmp_path / "words.csv"
    code = main([str(path), "--text", "premise", "hypothesis", "--csv", str(out_csv)])
    text = capsys.readouterr().out
    assert code == 1
    assert "[SHORTCUT] hypothesis alone" in text
    assert pd.read_csv(out_csv).shape[0] > 0


def test_cli_clean_data_exit_code(tmp_path, capsys):
    path = tmp_path / "clean.jsonl"
    cc.make_example(1500, seed=1, shortcuts=False).to_json(path, orient="records", lines=True)
    assert main([str(path), "--text", "premise", "hypothesis"]) == 0


def test_tokenizer_keeps_contractions():
    assert cc.tokenize("They don't know, ca n't stop") == ["they", "don't", "know", ",", "ca", "n't", "stop"]
    assert cc.tokenize("'quoted'") == ["'", "quoted", "'"]


def test_zero_width_joiners_stay_inside_words():
    assert cc.tokenize("धेरै मन पर्\u200dयो।") == ["धेरै", "मन", "पर्\u200dयो", "।"]
    assert cc.tokenize("क्\u200cष") == ["क्\u200cष"]
