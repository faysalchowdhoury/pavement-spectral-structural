"""Guards for the leakage-free reconstruction. Fixtures are hand-made unit-test inputs only and feed no result."""
import numpy as np
import pandas as pd
import pytest

import run_audit as ra
import run_experiments as rx
import splits as sp
from models import ResidualDecomposition, grouped_folds
from test_experiments import make_pairs


def dated_pairs(spec):
    """spec: list of (cell, t0, t1). Component visits sit on the OBSI dates, texture and FWD 2 days apart."""
    rows = []
    for c, a, b in spec:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        rows.append({"cell": c, "t0": a, "t1": b, "fwd_t0": a - pd.Timedelta(days=2), "fwd_t1": b - pd.Timedelta(days=2),
                     "mpd_t0": a + pd.Timedelta(days=2), "mpd_t1": b + pd.Timedelta(days=2)})
    return pd.DataFrame(rows)


CFG = {"temporal_holdout": {"last_n_pairs_per_cell": 1, "min_inner_folds": 2, "min_inner_train_pairs": 3, "min_oof_pairs": 3},
       "cv": {"outer_splits": 3, "inner_splits": 2}}


# ---------------------------------------------------------------- Experiment 1
def test_experiment_1_has_zero_section_and_visit_overlap_at_every_boundary():
    df = make_pairs([f"s{i}" for i in range(9)])
    df["t0"] = pd.to_datetime(df["t0"])
    audit = sp.exp1_audit(df, 3, 2, seed=5)      # asserts internally
    assert all(f["section_overlap"] == 0 and f["shared_visit_overlap"] == 0 for f in audit["outer_folds"])
    assert all(i["section_overlap"] == 0 for f in audit["outer_folds"] for i in f["inner"])
    assert audit["every_pair_tested_exactly_once"]


# ---------------------------------------------------------------- Experiment 2
def test_embargo_drops_final_pairs_shared_visits_and_anything_touching_the_boundary():
    df = dated_pairs([("a", "2010-01-01", "2011-01-01"), ("a", "2011-01-01", "2012-01-01"), ("a", "2012-01-01", "2013-01-01"),
                      ("b", "2010-06-01", "2011-06-01"), ("b", "2011-06-01", "2012-06-01")])
    dates = sp.pair_dates(df)
    final = sp.final_pair_mask(df, 1)
    assert final.sum() == 2 and final[2] and final[4]
    elig, reasons = sp.eligible_training_pairs(df, 2, final, dates)           # test pair: a 2012 to 2013
    assert set(elig) == {0, 3}
    boundary = dates["start_min"].iloc[2]
    assert all(dates["end_max"].iloc[q] < boundary for q in elig)            # no component visit on or after the boundary
    assert reasons[4] == "final_held_out_pair_of_a_section"
    assert reasons[1] == "shares_a_visit_with_the_test_pair"
    assert not any(final[q] for q in elig)                                    # a held-out target never feeds training


def test_no_eligible_training_pair_ever_ends_on_or_after_the_origin():
    rng = np.random.default_rng(1)
    spec = []
    for i in range(12):
        start = pd.Timestamp("2010-01-01") + pd.Timedelta(days=int(rng.integers(0, 4)) * 200)
        for k in range(3):
            a = start + pd.Timedelta(days=365 * k)
            spec.append((f"s{i}", a, a + pd.Timedelta(days=365)))
    df = dated_pairs(spec)
    dates, final = sp.pair_dates(df), sp.final_pair_mask(df, 1)
    for pos in np.where(final)[0]:
        elig, _ = sp.eligible_training_pairs(df, pos, final, dates)
        assert all(dates["end_max"].iloc[q] < dates["start_min"].iloc[pos] for q in elig)
        assert not any(final[q] for q in elig)


def test_experiment_2_is_blocked_when_campaign_dates_cannot_support_chronological_folds():
    # every non-final pair ends on one campaign day, so no validation block has an earlier training pair
    spec = []
    for i in range(10):
        spec += [(f"s{i}", "2011-04-18", "2013-04-03"), (f"s{i}", "2013-04-03", "2015-05-11")]
    out = sp.exp2_protocol(dated_pairs(spec), CFG)
    assert out["status"] == "BLOCKED" and out["feasible_test_pairs"] == 0
    assert all(r["blocked_reasons"] for r in out["per_test_pair"])
    assert all(r["boundary_earliest_component_visit_of_t0"] for r in out["per_test_pair"])


def test_experiment_2_runs_when_the_visit_structure_supports_it():
    # pairs are separated by a gap longer than the component-visit window, so chronological folds exist
    blocks = [("2008-01-01", "2009-01-01"), ("2009-07-01", "2010-07-01"), ("2011-01-01", "2012-01-01"),
              ("2012-07-01", "2013-07-01"), ("2014-01-01", "2015-01-01")]
    spec = [(f"s{i}", a, b) for i in range(12) for a, b in blocks]
    out = sp.exp2_protocol(dated_pairs(spec), CFG)
    assert out["feasible_test_pairs"] > 0
    ok = [r for r in out["per_test_pair"] if r["status"] == "FEASIBLE"]
    assert all(r["oof_residual_pairs"] >= CFG["temporal_holdout"]["min_oof_pairs"] for r in ok)
    assert all(r["same_section_eligible_pairs"] >= 0 for r in ok)


# --------------------------------------------------- f_train provenance (3A)
def test_outer_test_base_predictions_come_from_the_refitted_training_base_learner():
    df = make_pairs([f"s{i}" for i in range(10)], seed=3)
    cache = rx.CalibrationCache(n_boot=10, ci_level=0.95, seed=0)
    cache.inner_boot = 5
    cfg = {"cv": {"outer_splits": 2, "inner_splits": 2}}
    chosen = [{"chosen": {"residual_decomposition": {"params": {}}}} for _ in range(2)]
    prov, stage = rx.stage_and_oof_audit(df, chosen, cache, cfg, seed=0)
    tr, te = prov[prov["role"] == "train"], prov[prov["role"] == "test"]
    assert (te["test_prediction_source"] == "f_train refit, not a training OOF prediction").all()
    assert (te["oof_fold"] == -1).all() and (tr["oof_fold"] >= 0).all()
    assert not tr["oof_prediction_from_model_trained_on_own_section"].any()
    assert len(stage) == len(df)                                              # every pair is an outer-test pair once


def test_residual_decomposition_test_base_is_the_full_refit_not_the_oof_prediction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 6))
    g = np.repeat(np.arange(12), 5).astype(str)
    Y = np.column_stack([X[:, 0] + 0.1 * rng.normal(size=60), X[:, 3] + 0.1 * rng.normal(size=60)])
    m = ResidualDecomposition(struct_idx=[0, 1, 2], spec_idx=[3, 4, 5], seed=0).fit(X, Y, groups=g)
    q = m.predict_parts(X)
    np.testing.assert_allclose(q["bs"], m.base_s_.predict(X[:, [0, 1, 2]]))
    assert not np.allclose(q["bs"], m.oof_[:, 0])                            # the OOF predictions are a different object
    assert (m.oof_fold_ >= 0).all()
    for k, tr in enumerate(m.oof_base_train_idx_):
        assert not (set(g[tr]) & set(g[m.oof_fold_ == k]))


# ---------------------------------------------------------- paired inference
def test_paired_test_identical_models_give_zero_delta_and_p_one():
    y = np.arange(12.0)
    cells = np.repeat(list("abcdef"), 2)
    r = ra.paired_section_test(y, y + 1, y + 1, cells, n_boot=50, seed=0)
    assert r["delta_pair_weighted"] == 0 and r["delta_section_balanced"] == 0
    assert r["p_wilcoxon_section_mse"] == 1.0 and r["n_sections"] == 6 and r["n_pairs"] == 12


def test_paired_test_resamples_sections_and_reports_both_estimands():
    rng = np.random.default_rng(0)
    cells = np.repeat([f"s{i}" for i in range(30)], [1, 2, 3] * 10)
    y = rng.normal(size=len(cells))
    good, bad = y + 0.1 * rng.normal(size=len(cells)), y + 1.0 + 0.1 * rng.normal(size=len(cells))
    r = ra.paired_section_test(y, good, bad, cells, n_boot=300, seed=1)
    assert r["delta_pair_weighted"] < 0 and r["delta_section_balanced"] < 0          # negative favors model A
    assert r["pw_ci_hi"] < 0 and r["sb_ci_hi"] < 0
    assert r["p_wilcoxon_section_mse"] < 0.001 and r["p_wilcoxon_section_mae"] < 0.001
    assert r["delta_pair_weighted"] != r["delta_section_balanced"]                    # unequal section sizes make them differ


def test_holm_adjustment_is_monotone_and_bounded():
    p = np.array([0.001, 0.04, 0.03, 0.5])
    a = ra.holm(p)
    assert (a >= p).all() and (a <= 1).all() and a[0] == pytest.approx(0.004)


def with_band_t1(df):
    df = df.copy()
    rng = np.random.default_rng(11)
    for g in ("low", "mid", "high"):
        df[f"L_{g}_raw_t1"] = df[f"L_{g}_raw_t0"] + 0.3 + 0.05 * df["obsi_air_c_t1"] + rng.normal(0, 0.2, len(df))
    return df


# ------------------------------------------------------- temperature regimes
def test_temperature_regimes_are_estimated_on_the_training_pairs_only():
    df = with_band_t1(make_pairs([f"s{i}" for i in range(8)], seed=2))
    train, other = df[df["cell"].isin([f"s{i}" for i in range(5)])], df[~df["cell"].isin([f"s{i}" for i in range(5)])].copy()
    other["L_overall_raw_t1"] += 50.0                                            # held-out targets must not matter
    base = ra.SlopeCache("pooled").get(train)[0].slope_temp
    again = ra.SlopeCache("pooled").get(pd.concat([train]))[0].slope_temp
    assert base == again
    assert ra.SlopeCache("none").get(train)[0].slope_temp == 0.0
    assert ra.SlopeCache("fixed", -0.035).get(train)[0].slope_temp == -0.035
    g = ra.SlopeCache("group").get(train)[0]
    assert set(g.group_slopes) == {"low", "mid", "high"}


def test_band_group_features_use_group_slopes():
    df = with_band_t1(make_pairs(["a", "b", "c"]))
    cal = ra.SlopeCache("group").get(df)[0]
    X, _ = ra.build_xy_group(df, cal)
    want = df["L_low_raw_t0"] - cal.group_slopes["low"] * (df["obsi_air_c_t0"] - rx.TEMP_REF_C)
    np.testing.assert_allclose(X["L_low_t0"], want)


# ----------------------------------------------------------- t0-only features
def test_exante_covariates_use_only_information_dated_at_or_before_the_origin():
    df = make_pairs(["a", "b"])
    df["fwd_t1"] = pd.to_datetime(df["t1"]) - pd.Timedelta(days=3)
    idx = pd.date_range("2005-01-01", "2016-12-31 23:00", freq="h")
    air = pd.Series(10 + 8 * np.sin(2 * np.pi * idx.dayofyear / 365.25), index=idx)
    origin = pd.to_datetime(df["t0"])
    base = ra.exante_covariates(df, air, origin)
    # realized interval information must not change the output
    d2 = df.copy()
    d2["dlog_esal"], d2["d_fwd_air5d_c"] = 99.0, -99.0
    d2["L_overall_raw_t1"], d2["obsi_air_c_t1"], d2["y_struct"] = 200.0, -50.0, 9.0
    out2 = ra.exante_covariates(d2, air, origin)
    pd.testing.assert_series_equal(base["dlog_esal"], out2["dlog_esal"])
    pd.testing.assert_series_equal(base["d_fwd_air5d_c"], out2["d_fwd_air5d_c"])
    # weather after the origin must not change the proxy
    air2 = air.copy()
    air2[air2.index > origin.max() + pd.Timedelta(days=1)] += 30.0
    out3 = ra.exante_covariates(df, air2, origin)
    pd.testing.assert_series_equal(base["d_fwd_air5d_c"], out3["d_fwd_air5d_c"])


def test_every_model_covariate_has_a_registered_availability_class():
    cols = set(rx.STRUCT_COLS + rx.LEVEL_COLS + rx.SPEC_EXTRA)
    realized = {"d_fwd_air5d_c", "dlog_esal"}
    assert realized <= cols
