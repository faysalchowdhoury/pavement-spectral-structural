import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_campaign_audit as ca  # noqa: E402


def _df():
    d = pd.to_datetime
    return pd.DataFrame({"cell": list("abcdef"),
                         "t0": d(["2013-04-03", "2013-04-03", "2014-03-26", "2014-03-26", "2017-11-16", "2017-11-20"]),
                         "t1": d(["2014-03-26", "2017-11-16", "2017-11-20", "2013-04-03", "2018-10-30", "2018-10-30"])})


def test_dates_within_ten_days_form_one_campaign():
    groups = ca.campaigns(_df())
    assert [len(g) for g in groups] == [1, 1, 2, 1]


def test_training_excludes_every_pair_touching_a_held_out_date():
    df = _df()
    for g in ca.campaigns(df):
        te = df[df["t1"].isin(g)]
        tr = df[~(df["t0"].isin(g) | df["t1"].isin(g))]
        used = set(tr["t0"]) | set(tr["t1"])
        assert not used & set(g)
        assert not set(te.index) & set(tr.index)


def test_covariate_set_has_no_basin_index():
    assert not {"D0_um_t0", "SCI_um_t0", "BDI_um_t0", "BCI_um_t0", "AREA_mm_t0"} & set(ca.COVARIATE_COLS)
