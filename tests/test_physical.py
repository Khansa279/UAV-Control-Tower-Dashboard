"""Checks for the physical flight data (Question 5).   Run: python -m pytest tests/test_physical.py

Expected values are recalculated from the raw CSV lines with plain Python, without src.physical.
"""
import csv
import math
import re
from html import unescape

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import insights
from src import physical as ph
from src import preprocessing as pp
from src import visualizations as viz

LABELS = {"benign": "Normal", "DoS": "De-auth DoS", "Replay": "Replay", "evil_twin": "Evil Twin", "FDI": "False Data Injection"}


@pytest.fixture(scope="module")
def raw_physical():
    """{scenario: list of dicts} for the five physical tables, parsed with plain Python."""
    tables, header, rows = {}, None, None
    with pp.RAW_PATH.open(encoding="utf-8-sig", newline="") as fh:
        for line in csv.reader(fh):
            if "class" in line:
                header, rows = line[: line.index("class") + 1], []
                if "frame.len" not in header:
                    tables[len(tables)] = rows
            else:
                rows.append(dict(zip(header, line)))
    return {LABELS[t[0]["class"]]: t for t in tables.values()}


@pytest.fixture(scope="module")
def phys():
    return ph.load_physical()


@pytest.fixture(scope="module")
def fs(phys):
    return ph.flight_summary(phys)


def by_hand(rows):
    """Flights of a Normal/DoS/Replay table: (peak speed, peak tilt, median height, battery used, seconds)."""
    flights, prev_t, prev_c = [], None, None
    for r in rows:
        t, c = float(r["flight_time"]), float(r["timestamp_p"])
        if prev_t is None or t < prev_t or abs(c - prev_c) > 60:
            flights.append([])
        flights[-1].append(r)
        prev_t, prev_c = t, c
    out = []
    for f in flights:
        speed = [math.sqrt(sum(float(r[k]) ** 2 for k in ("x_speed", "y_speed", "z_speed"))) for r in f]
        tilt = [max(abs(float(r["pitch"])), abs(float(r["roll"]))) for r in f]
        h = sorted(float(r["height"]) for r in f)
        mid = len(h) // 2
        out.append((max(speed), max(tilt), h[mid] if len(h) % 2 else (h[mid - 1] + h[mid]) / 2,
                    float(f[0]["battery"]) - float(f[-1]["battery"]), float(f[-1]["flight_time"]) - float(f[0]["flight_time"])))
    return out


# ------------------------------------------------------------------ data
def test_every_raw_physical_row_is_kept(raw_physical, phys):
    assert {s: len(r) for s, r in raw_physical.items()} == phys.scenario.value_counts().to_dict()
    assert list(raw_physical) == pp.SCENARIOS
    assert len(phys) == 4290 + 973 + 973 + 5473 + 807


def test_no_missing_values_or_impossible_readings(phys):
    ph.validate_physical(phys)
    assert not phys[["scenario", "flight", "tilt_deg"]].isna().to_numpy().any()
    direct = phys[phys.comparable]
    assert not direct[["height_cm", "speed", "battery_pct"]].isna().to_numpy().any()
    assert direct.battery_pct.between(0, 100).all() and (phys.tilt_deg >= 0).all()


def test_raw_tables_have_no_missing_values_and_known_duplicates(blocks):
    a = ph.audit(blocks, ph.build_physical(blocks)).set_index("scenario")
    assert a["missing values"].sum() == 0
    assert a["exact duplicate rows"].to_dict() == {"Normal": 0, "De-auth DoS": 0, "Replay": 0, "Evil Twin": 11, "False Data Injection": 0}
    assert (a["raw rows"] == a["processed rows"]).all()


def test_saved_physical_file_matches_fresh_run(blocks, phys):
    fresh = ph.build_physical(blocks)
    pd.testing.assert_frame_equal(fresh.reset_index(drop=True), phys.reset_index(drop=True), check_dtype=False)


@pytest.fixture(scope="module")
def blocks():
    return pp.load_raw_blocks()


# ------------------------------------------------------------------ calculations
@pytest.mark.parametrize("scenario", ph.DIRECT)
def test_flight_summary_against_raw(raw_physical, fs, scenario):
    expected, got = by_hand(raw_physical[scenario]), fs[fs.scenario.eq(scenario)].reset_index(drop=True)
    assert len(got) == len(expected)
    np.testing.assert_allclose(got.peak_speed, [e[0] for e in expected])
    np.testing.assert_allclose(got.peak_tilt, [e[1] for e in expected])
    np.testing.assert_allclose(got.typical_height, [e[2] for e in expected])
    np.testing.assert_allclose(got.battery_used, [e[3] for e in expected])
    np.testing.assert_allclose(got.seconds, [e[4] for e in expected])


def test_flight_counts(fs):
    assert fs.scenario.value_counts().to_dict() == {"Normal": 35, "De-auth DoS": 8, "Replay": 10, "Evil Twin": 6, "False Data Injection": 6}


def test_context_scenarios_keep_tilt_only(phys, fs):
    ctx = phys[~phys.comparable]
    assert ctx[["height_cm", "speed", "battery_pct", "seconds_into_flight"]].isna().all().all()
    assert fs[fs.scenario.isin(ph.CONTEXT)].peak_speed.isna().all()


def test_sudden_movement_by_hand(raw_physical, fs):
    n = by_hand(raw_physical["Normal"])
    speed_limit, tilt_limit = max(e[0] for e in n), max(e[1] for e in n)
    assert (speed_limit, tilt_limit) == (5.0, 11.0)
    mv = ph.sudden_movement(fs).set_index("scenario")
    for s in ph.DIRECT:
        f = by_hand(raw_physical[s])
        assert mv.loc[s, "fast"] == sum(e[0] > speed_limit for e in f)
        assert mv.loc[s, "tilted"] == sum(e[1] > tilt_limit for e in f)
        assert mv.loc[s, "either"] == sum(e[0] > speed_limit or e[1] > tilt_limit for e in f)
    assert mv.loc[ph.DIRECT, "either"].tolist() == [0, 0, 8]


def test_physical_cannot_be_matched_to_network(blocks, phys, df):
    check = ph.alignment_check(blocks, df, phys).set_index("scenario")
    assert not check.loc[["De-auth DoS", "Replay"], "same count of flights and recordings"].any()
    assert (check["physical rows"] != check["network packets"]).all()
    assert not {"frame_number", "recording", "sequence_number"} & set(phys.columns)   # nothing to join on


@pytest.fixture(scope="module")
def df():
    from src import analysis as an
    return an.add_behaviour_group(an.load_processed())


# ------------------------------------------------------------------ charts and findings
def test_speed_chart_matches_calculation(fs):
    lim = ph.normal_limits(fs)
    fig = viz.flight_dots(fs, "peak_speed", ph.DIRECT, lim["peak_speed"])
    for trace, s in zip(fig.data, ph.DIRECT):
        np.testing.assert_allclose(sorted(trace.x), sorted(fs.loc[fs.scenario.eq(s), "peak_speed"]))
    assert list(fig.data[-1].x) == [lim["peak_speed"]] * 2


def test_findings_quote_calculated_values(fs):
    assert insights.speed_finding(fs) == ("8 of 10 Replay flights moved faster than any normal flight (up to 31, against 5). "
                                          "De-auth DoS stayed in the normal range.")
    assert "4 of 10 Replay flights tilted more than any normal flight (up to 168°, against 11°)" in insights.tilt_finding(fs)
    title, text = insights.physical_recommendation_card(fs)
    assert title == "Watch flight speed and tilt"
    assert text == "Unusual speed or tilt: 8 of 10 Replay flights, 0 of 8 De-auth DoS flights."


def test_no_finding_without_a_difference(fs):
    calm = fs.assign(peak_speed=lambda d: d.peak_speed.clip(upper=5), peak_tilt=lambda d: d.peak_tilt.clip(upper=11))
    assert "No attack flight" in insights.speed_finding(calm) and "No attack flight" in insights.tilt_finding(calm)
    assert "did not separate" in insights.physical_recommendation_card(calm)[0]


# ------------------------------------------------------------------ flight timeline
LIMIT = 5.0


def raw_readings(raw_physical, scenario, flight):
    """Plain-Python (seconds since first reading, combined speed) of one flight, in file order."""
    rows, prev_t, prev_c, n = [], None, None, 0
    for r in raw_physical[scenario]:
        t, c = float(r["flight_time"]), float(r["timestamp_p"])
        if prev_t is None or t < prev_t or abs(c - prev_c) > 60:
            n += 1
        prev_t, prev_c = t, c
        if n == flight:
            rows.append((c, math.sqrt(sum(float(r[k]) ** 2 for k in ("x_speed", "y_speed", "z_speed")))))
    return [(c - rows[0][0], v) for c, v in rows]


def test_recorded_order_is_reliable(phys):
    check = ph.timeline_check(phys).set_index("scenario")
    assert (check["flights in strict time order"] == check["flights"]).all()
    assert check["longest gap (s)"].max() < 1 and check["typical gap (s)"].between(.5, .6).all()


@pytest.mark.parametrize("scenario,flight", [("Normal", 11), ("De-auth DoS", 3), ("Replay", 9), ("Replay", 3)])
def test_timeline_readings_are_the_recorded_readings(raw_physical, phys, scenario, flight):
    r = ph.flight_readings(phys, scenario, flight, LIMIT)
    expected = raw_readings(raw_physical, scenario, flight)
    assert len(r) == len(expected) and r.reading.tolist() == list(range(1, len(r) + 1))
    np.testing.assert_allclose(r.elapsed_s, [e[0] for e in expected], atol=1e-6)
    np.testing.assert_allclose(r.speed, [e[1] for e in expected])
    assert r.above.tolist() == [e[1] > LIMIT for e in expected] and r.elapsed_s.is_monotonic_increasing


def test_bursts_by_hand(raw_physical, phys):
    b = ph.bursts(phys, LIMIT).set_index("flight")
    assert set(b.scenario) == {"Replay"} and len(b) == 8
    for f, row in b.iterrows():
        e = raw_readings(raw_physical, "Replay", f)
        above = [v > LIMIT for _, v in e]
        assert row.above == sum(above) and row.readings == len(e)
        assert row.stretches == sum(1 for i, a in enumerate(above) if a and (i == 0 or not above[i - 1]))
        assert row.starts_at == pytest.approx(e[above.index(True)][0] / e[-1][0])
    assert insights.burst_finding(ph.bursts(phys, LIMIT)) == (
        "In 8 Replay flights, 4% to 21% of readings went above the normal maximum, in one stretch that began 64% to 97% of the way through the flight.")


def test_timeline_chart_plays_the_readings_in_order(phys):
    panels = [dict(label="Normal · flight 11", color="#2FAA86", r=ph.flight_readings(phys, "Normal", 11, LIMIT)),
              dict(label="Replay · flight 9", color="#C9901C", r=ph.flight_readings(phys, "Replay", 9, LIMIT))]
    fig = viz.flight_timeline(panels, LIMIT)
    assert len(fig.frames) == max(len(p["r"]) for p in panels) == 104
    for k in (0, 30, 89, 103):
        fr = fig.frames[k]
        for i, p in enumerate(panels):
            r, j = p["r"], min(k, len(p["r"]) - 1)
            line, hot, dot = fr.data[3 * i], fr.data[3 * i + 1], fr.data[3 * i + 2]
            np.testing.assert_allclose(line.y, r.speed[: j + 1])           # exactly the readings so far, no smoothing
            np.testing.assert_allclose(line.x, r.elapsed_s[: j + 1])
            np.testing.assert_allclose(hot.y, r.speed[: j + 1][r.above[: j + 1]])
            assert list(dot.y) == [r.speed.iloc[j]] and all(v > LIMIT for v in hot.y)
            assert f"Reading {j + 1} of {len(r)}" in fr.layout.annotations[i].text
    assert [t.line.width for t in fig.data if t.mode == "lines" and t.y is not None and len(t.y) == 2] == [3, 3]   # reference line


# ------------------------------------------------------------------ pages
def page(name):
    return AppTest.from_file(str(pp.ROOT / "app.py"), default_timeout=60).run().switch_page(f"views/{name}.py").run()


def text_of(at):
    return unescape(" ".join(m.value for m in at.markdown if "<style>" not in m.value) + " " + " ".join(c.value for c in at.caption))


def test_physical_page_has_timeline_and_no_recommendation_section():
    at = page("physical_behaviour")
    assert not at.exception and not at.error
    text = text_of(at)
    assert "How do physical UAV flight measurements differ across normal operations and simulated cyberattack scenarios?" in text
    assert "Flight timeline" in text and "Speed during the flight" in text and "Replay flight 9: 4 of 90 readings" in text
    assert "Recommendation" not in text and "Height" not in text and "Battery" not in text
    assert not re.search(r"\bnan\b|None%", text)
    assert len(at.get("plotly_chart")) == 3
    for choice in ("Normal", "De-auth DoS", "Replay"):
        at.segmented_control(key="tl_scenario").set_value(choice).run()
        assert not at.exception and not at.error
        assert len(at.get("plotly_chart")) == 3


def test_navigation_order_and_final_story():
    src = (pp.ROOT / "app.py").read_text()
    order = [m for m in re.findall(r'views/(\w+)\.py', src)]
    assert order == ["overview", "network_analysis", "physical_behaviour", "monitoring_indicators", "business_insights"]


def test_requested_lines_are_gone():
    removed = {"monitoring_indicators": ["Context only. A high score", "not proof of attack detection"],
               "business_insights": ["not certified risk ratings", "High means watch first"],
               "network_analysis": ["Different equipment and no normal baseline of its own. Context only."]}
    for name, parts in removed.items():
        text = text_of(page(name))
        assert not any(part in text for part in parts), name


def test_business_insights_holds_every_recommendation_including_physical():
    text = text_of(page("business_insights"))
    assert "Watch flight speed and tilt" in text
    assert "8 of 10 Replay flights, 0 of 8 De-auth DoS flights" in text
