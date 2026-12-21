import pandas as pd

from stage0b_global_matching import build_forecast_pairs


def triples(dates, cell="A"):
    return pd.DataFrame({"cell": cell, "date_obsi": pd.to_datetime(dates)})


def maint(rows):
    return pd.DataFrame([{"cell": c, "date": pd.Timestamp(d) if d else pd.NaT} for c, d in rows],
                        columns=["cell", "date"])


def test_event_between_observations_excludes_pair():
    p = build_forecast_pairs(triples(["2020-01-01", "2021-01-01", "2022-01-01"]),
                             maint([("A", "2021-06-01")]), post_event_exclusion_days=0)
    assert p["clean"].tolist() == [True, False]
    assert p.loc[1, "reason"] == "maintenance_between_observations"


def test_post_event_window_excludes_pair_starting_right_after_event():
    p = build_forecast_pairs(triples(["2020-01-10", "2021-01-10"]),
                             maint([("A", "2020-01-01")]), post_event_exclusion_days=90)
    assert p["clean"].tolist() == [False]
    assert p.loc[0, "reason"] == "post_event_window"


def test_unknown_event_date_excludes_whole_cell():
    p = build_forecast_pairs(triples(["2020-01-01", "2021-01-01"]), maint([("A", None)]))
    assert not p["clean"].any()
    assert p.loc[0, "reason"] == "maintenance_date_unknown"


def test_other_cells_events_do_not_leak():
    p = build_forecast_pairs(triples(["2020-01-01", "2021-01-01"]), maint([("B", "2020-06-01")]))
    assert p["clean"].tolist() == [True]


def test_no_pair_spans_an_event():
    p = build_forecast_pairs(triples(["2019-01-01", "2020-01-01", "2021-01-01", "2022-01-01"]),
                             maint([("A", "2020-06-01")]), post_event_exclusion_days=0)
    clean = p[p["clean"]]
    for r in clean.itertuples():
        assert not (r.t0 < pd.Timestamp("2020-06-01") <= r.t1)
