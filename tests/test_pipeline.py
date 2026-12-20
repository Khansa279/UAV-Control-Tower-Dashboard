"""Checks for preprocessing, calculations, insights and the four pages.   Run: python -m pytest

Expected values are recalculated here directly from the raw CSV lines, without using src.analysis,
so a mistake in the dashboard code cannot hide itself.
"""
import csv
import re
from html import unescape
from statistics import median

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import analysis as an
from src import insights
from src import preprocessing as pp
from src import visualizations as viz


@pytest.fixture(scope="session")
def raw():
    """{raw label: list of dicts} for the five network tables, parsed with plain Python."""
    tables, header, rows = {}, None, None
    with pp.RAW_PATH.open(encoding="utf-8-sig", newline="") as fh:
        for line in csv.reader(fh):
            if "class" in line:
                header, rows = line[: line.index("class") + 1], []
                if "frame.len" in header:
                    tables[len(tables)] = rows
            else:
                rows.append(dict(zip(header, line)))
    return {t[0]["class"]: t for t in tables.values()}


@pytest.fixture(scope="session")
def blocks():
    return pp.load_raw_blocks()


@pytest.fixture(scope="session")
def df():
    return an.add_behaviour_group(an.load_processed())


@pytest.fixture(scope="session")
def rank(df):
    return an.rank_indicators(df)


# ------------------------------------------------------------------ data
def test_raw_file_is_unchanged():
    assert pp.sha256(pp.RAW_PATH) == pp.RAW_SHA256


def test_counts_match_raw(raw, df):
    expected = {pp.LABEL_MAP[k]: len(v) for k, v in raw.items()}
    assert expected == {"Normal": 9425, "De-auth DoS": 11671, "Replay": 12006, "Evil Twin": 5683, "False Data Injection": 3473}
    assert df.scenario.value_counts().to_dict() == expected


def test_saved_file_matches_fresh_run(blocks, df):
    fresh = pp.build_processed(blocks)
    saved = df.drop(columns="behaviour")
    assert list(fresh.columns) == list(saved.columns) and len(fresh) == len(saved)
    for c in ("scenario", "message_type", "recording", "packet_size_bytes", "airtime_us"):
        assert (fresh[c].to_numpy() == saved[c].to_numpy()).all(), c
    np.testing.assert_allclose(fresh.gap_ms, saved.gap_ms)


def test_no_missing_or_duplicate_network_rows(blocks):
    for b in (b for b in blocks if b.kind == "network"):
        num = pp.to_numeric(b)
        assert num.isna().sum().sum() == 0 and not num.duplicated().any()


def test_packet_size_correction_matches_standard_messages(df):
    """Fixed-size Wi-Fi messages must have the same size in every capture once overhead is removed."""
    for t, s, size in [(2, 12, 26), (2, 4, 24), (0, 8, 104), (0, 5, 98)]:
        m = df[df.frame_type_code.eq(t) & df.frame_subtype_code.eq(s)]
        for setup in ("A", "C"):
            assert m[m.capture_setup.eq(setup)].packet_size_bytes.mode()[0] == size


def test_gaps_only_where_measurable(df):
    assert df.loc[df.capture_setup.ne("A"), "gap_ms"].isna().all()
    a = df[df.capture_setup.eq("A")]
    assert a.gap_ms.isna().sum() == a.groupby(["scenario", "recording"]).ngroups == 53


def test_old_cleaning_rule_is_explained(blocks):
    old = pp.compare_legacy(blocks)
    if old is None:
        pytest.skip("earlier cleaned file not present")
    assert old["rule_identified"] and old["rows_dropped"] == 1033


def test_bad_input_gives_readable_errors(tmp_path):
    with pytest.raises(pp.DataError, match="not found"):
        pp.load_raw_blocks(tmp_path / "none.csv")
    with pytest.raises(pp.DataError, match="not found"):
        an.load_processed(tmp_path / "none.csv")
    bad = tmp_path / "bad.csv"
    bad.write_text("scenario,x\nNormal,1\n")
    with pytest.raises(pp.DataError, match="missing columns"):
        an.load_processed(bad)
    bad.write_text("")
    with pytest.raises(pp.DataError, match="could not be read"):
        an.load_processed(bad)
    text = pp.Block("network", "Normal", "benign", 1, pd.DataFrame({"frame.len": ["12", "abc"], "class": ["benign"] * 2}))
    with pytest.raises(pp.DataError, match="Non-numeric"):
        pp.to_numeric(text)


# ------------------------------------------------------------------ calculations
def test_kpis(raw, df):
    k = an.overview_kpis(df)
    total = sum(map(len, raw.values()))
    assert (k["total"], k["normal"], k["attack"]) == (total, len(raw["benign"]), total - len(raw["benign"]))
    assert k["normal_pct"] + k["attack_pct"] == pytest.approx(100)
    assert k["attack_categories"] == 4
    assert an.scenario_counts(df).percent.sum() == pytest.approx(100)


@pytest.mark.parametrize("label", ["benign", "DoS attack", "Replay", "evil_twin", "FDI"])
def test_key_measures_against_raw(raw, df, label):
    rows = raw[label]
    m = an.key_measures(df[df.scenario.eq(pp.LABEL_MAP[label])])
    overhead = {"evil_twin": 45, "FDI": 36}.get(label, 0)
    off = [r for r in rows if r["wlan.fc.type"] == "0" and r["wlan.fc.subtype"] in ("10", "12")]
    data = [r for r in rows if r["wlan.fc.type"] == "2" and r["wlan.fc.subtype"] in ("0", "8")]
    small = [r for r in rows if float(r["frame.len"]) - overhead <= 40]
    assert m["disconnect_pct"] == pytest.approx(len(off) / len(rows) * 100)
    assert m["data_pct"] == pytest.approx(len(data) / len(rows) * 100)
    assert m["small_pct"] == pytest.approx(len(small) / len(rows) * 100)
    if overhead:
        assert m["median_gap_ms"] is None
    else:
        counter = [float(r["frame.number"]) for r in rows]
        gaps = [float(r["time_since_last_packet"]) * 1000 for i, r in enumerate(rows) if i and counter[i] >= counter[i - 1]]
        assert m["median_gap_ms"] == pytest.approx(median(gaps))


def test_difference_score_limits_and_by_hand(raw, df):
    n, d = df[df.scenario.eq("Normal")], df[df.scenario.eq("De-auth DoS")]
    for i in an.INDICATORS:
        assert an.difference_score(n, n, i) == 0
        assert 0 <= an.difference_score(n, d, i) <= 100
        assert an.difference_score(n, d, i) == pytest.approx(an.difference_score(d, n, i))

    def shares(rows):
        size = [float(r["frame.len"]) for r in rows]
        return [sum(s <= 40 for s in size) / len(size), sum(40 < s <= 120 for s in size) / len(size), sum(s > 120 for s in size) / len(size)]
    by_hand = sum(abs(a - b) for a, b in zip(shares(raw["benign"]), shares(raw["DoS attack"]))) / 2 * 100
    assert an.difference_score(n, d, an.BY_KEY["size"]) == pytest.approx(by_hand)


def test_every_value_falls_in_a_named_group(df):
    for i in an.INDICATORS:
        assert an.grouped(df, i).isna().sum() == df[i.column].isna().sum(), i.key


def test_ranking_is_ordered_fair_and_stable(df, rank):
    assert rank.score.is_monotonic_decreasing and (rank.recordings == 18).all()
    identifiers = {"scenario", "traffic_group", "capture_setup", "recording", "timestamp", "frame_number", "sequence_number"}
    assert identifiers.isdisjoint({i.column for i in an.INDICATORS})
    # Packets labelled both DoS and Replay must not drive the result.
    clean = an.rank_indicators(df[~df.label_conflict]).set_index("key").score
    assert (clean - rank.set_index("key").score).abs().max() < 1
    # The top two must not depend on the hand-chosen ranges.
    n, scores = df[df.scenario.eq("Normal")], {}
    for i in an.INDICATORS:
        j = i
        if i.edges:
            cuts = df.loc[df.capture_setup.eq("A"), i.column].quantile(np.arange(.1, 1, .1))
            e = tuple(np.unique([-np.inf, *cuts, np.inf]))
            j = an.Indicator(i.key, i.label, i.column, "", "", e, tuple(map(str, range(len(e) - 1))))
        scores[i.key] = np.mean([an.difference_score(df[df.scenario.eq(s)], n, j) for s in an.DIRECT])
    assert set(sorted(scores, key=scores.get)[-2:]) == set(rank.key[:2])


def test_priority_rule():
    assert [an.priority(60, 1), an.priority(60, .2), an.priority(20, .9), an.priority(20, .1)] == ["High", "Moderate", "Moderate", "Low"]


def test_replay_split(df):
    assert insights.replay_split(df) == {"total": 12, "flood": 4, "quiet": 8}


# ------------------------------------------------------------------ insights
def test_findings_quote_calculated_values(df, rank):
    assert insights.mix_finding(df, "message", "De-auth DoS") == (
        "Disconnect commands account for 79% of De-auth DoS traffic, compared with 0% in normal traffic.")
    assert "from 30.8 ms in normal traffic to 2.8 ms" in insights.gap_finding(df, "De-auth DoS")
    assert insights.gap_finding(df, "Evil Twin").endswith("measure packet gaps.")
    assert "all 18" in insights.ranking_finding(rank)
    m = an.score_matrix(df, [an.REPLAY_FLOOD, an.REPLAY_QUIET])
    text = insights.matrix_finding(m)
    assert "Wi-Fi Message Type differs most in Replay with Flood (80%)" in text and "Airtime Reservation in Quiet Replay (59%)" in text


def test_no_finding_without_a_difference(df):
    """If an 'attack' is just normal traffic relabelled, nothing may be reported."""
    n = df[df.scenario.eq("Normal")]
    same = pd.concat([n, n.assign(scenario="De-auth DoS")])
    for i in an.INDICATORS:
        assert "looks similar to normal" in insights.mix_finding(same, i.key, "De-auth DoS")
    assert "stays close to normal" in insights.gap_finding(same, "De-auth DoS")


def test_quiet_replay_comparison(df):
    m = an.comparison_matrix(df, [an.NORMAL, an.REPLAY_QUIET])
    n, q = m.loc[an.NORMAL], m.loc[an.REPLAY_QUIET]
    assert [round(n.median_gap_ms, 1), round(q.median_gap_ms, 1), n.median_airtime_us, q.median_airtime_us] == [30.8, 28.9, 44, 162]
    assert insights.versus_normal(q.median_gap_ms, n.median_gap_ms) == (True, "Close to normal")
    assert insights.versus_normal(q.median_airtime_us, n.median_airtime_us) == (False, "3.7 times longer")


def test_five_supported_recommendations(df):
    assert [t for t, _ in insights.recommendations(df)] == [
        "Track disconnect commands", "Monitor airtime reservation", "Use packet timing as supporting evidence",
        "Prepare a response for traffic floods", "Establish a normal baseline"]


def test_disconnect_chart_matches_raw(raw, df):
    """Every bar must equal the share of disconnect commands counted directly in the raw file."""
    flood, quiet, last = [], [], None
    is_cut = lambda r: r["wlan.fc.type"] == "0" and r["wlan.fc.subtype"] in ("10", "12")
    recordings = []
    for r in raw["Replay"]:
        if last is None or float(r["frame.number"]) < last:
            recordings.append([])
        last = float(r["frame.number"])
        recordings[-1].append(is_cut(r))
    for g in recordings:
        (flood if sum(g) / len(g) >= .5 else quiet).append(g)
    share = lambda x: sum(x) / len(x) * 100
    expected = [share([is_cut(r) for r in raw["benign"]]), share(sum(quiet, [])),
                share([is_cut(r) for r in raw["DoS attack"]]), share(sum(flood, []))]
    d = an.disconnect_summary(df)
    np.testing.assert_allclose(viz.disconnect_bars(d).data[0].x, expected)
    assert list(d.recordings) == [35, len(quiet), 6, len(flood)] == [35, 8, 6, 4]


# ------------------------------------------------------------------ pages
PAGES = ["overview", "network_analysis", "monitoring_indicators", "business_insights"]


def open_page(name):
    at = AppTest.from_file(str(pp.ROOT / "app.py"), default_timeout=60).run()
    return at if name == "overview" else at.switch_page(f"views/{name}.py").run()


def content(at):
    assert not at.exception and not at.error
    return unescape(" ".join(m.value for m in at.markdown if "<style>" not in m.value))


@pytest.mark.parametrize("name", PAGES)
def test_page_opens(name):
    at = open_page(name)
    text = content(at)
    assert not re.search(r"\bnan\b|None%", text)
    words = len(re.sub(r"<[^>]+>", " ", text).split())
    assert words <= 300, f"{name} shows {words} words; keep long explanations in the guide"


def test_network_filter_updates_everything():
    at, seen = open_page("network_analysis"), []
    for s in an.ATTACKS:
        at.segmented_control(key="scenario").set_value(s).run()
        text = content(at)
        assert (f"{s} used different equipment" in text) == (s in an.CONTEXT)
        seen.append(text)
    assert len(set(seen)) == 4
    for i in an.INDICATORS:
        at.selectbox(key="explore").set_value(i.key).run()
        assert f'<span class="ct">{i.label}</span>' in content(at)


def test_ranking_filter():
    at = open_page("monitoring_indicators")
    for s in ["Both attacks", *an.DIRECT]:
        at.segmented_control(key="rank_for").set_value(s).run()
        content(at)
    assert not at.selectbox   # the repeated single-indicator chart was removed


def test_business_page_tells_the_story():
    text = content(open_page("business_insights"))
    for part in ("Only some Replay attacks look like DoS", "28.9 ms", "162 µs", "not certified risk ratings", insights.TAKEAWAY):
        assert part in text
    assert "Limits of" not in text


def test_no_folder_named_pages():
    """Streamlit runs files in a 'pages' folder on their own, without app.py, so the theme would be missing
    whenever the first visit after a start goes straight to a sub-page."""
    assert not (pp.ROOT / "pages").exists()
