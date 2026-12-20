"""Turns calculated results into one-sentence findings and recommendations.

Every number comes from src.analysis. A difference is only reported when it is large enough to
matter (see the thresholds). Longer explanations live in Presentation_Guide.docx.
"""
from __future__ import annotations

import pandas as pd

from src import analysis as an
from src.analysis import ATTACKS, BY_KEY, DIRECT, NORMAL, REPLAY_FLOOD, REPLAY_QUIET

MIN_POINTS = 10.0   # smallest change in a percentage worth reporting (percentage points)
MIN_RATIO = 1.5     # values closer than this factor are called similar

TAKEAWAY = ("Do not rely on a single network indicator. Establish a normal baseline and monitor multiple "
            "indicators together.")

# Category names written so that they can start a sentence.
PHRASES = {
    "Data transfer": "Data transfer messages", "Status signal": "Status signals", "Disconnect command": "Disconnect commands",
    "Network discovery": "Network discovery messages", "Joining network": "Joining messages",
    "Up to 40 bytes": "Packets of up to 40 bytes", "41–120 bytes": "Packets of 41–120 bytes", "Over 120 bytes": "Packets over 120 bytes",
    "Up to 50 µs": "Packets reserving up to 50 µs", "51–100 µs": "Packets reserving 51–100 µs",
    "101–200 µs": "Packets reserving 101–200 µs", "Over 200 µs": "Packets reserving over 200 µs",
    **{f"{g}": f"Gaps of {g[0].lower() + g[1:]}" for g in BY_KEY["gap"].levels},
    "None": "Packets carrying no data", "1–50 bytes": "Packets carrying 1–50 bytes", "Over 50 bytes": "Packets carrying over 50 bytes",
    "Wi-Fi only (no internet data)": "Wi-Fi only packets", "Other network data": "Other network packets",
}


def pct(v: float) -> str:
    """Percentage without pretending that a tiny share is exactly zero, or a near-total exactly 100."""
    if 0 < v < 0.1:
        return "under 0.1%"
    if 99.9 < v < 100:
        return "over 99.9%"
    return f"{v:.0f}%" if v >= 10 or v == 0 else f"{v:.1f}%"


def ms(v: float) -> str:
    return f"{v:.1f} ms" if v < 100 else f"{v:,.0f} ms"


# --------------------------------------------------------------------------- page 1
def scenario_finding(counts: pd.DataFrame) -> str:
    a = counts[counts.scenario.isin(ATTACKS)].sort_values("packets")
    return f"{a.iloc[-1].scenario} has the most packets and {a.iloc[0].scenario} the fewest."


# --------------------------------------------------------------------------- page 2
def mix_finding(df: pd.DataFrame, key: str, scenario: str) -> str:
    """The largest change between normal traffic and one attack, in one sentence."""
    a, n = (an.mix(df[df.scenario.eq(s)], BY_KEY[key]) for s in (scenario, NORMAL))
    if a.empty or n.empty:
        return "Not recorded in this capture."
    d = a - n
    if d.abs().max() < MIN_POINTS:
        return f"{scenario} looks similar to normal traffic here."
    k = d.abs().idxmax()
    return f"{PHRASES.get(k, k)} account for {pct(a[k])} of {scenario} traffic, compared with {pct(n[k])} in normal traffic."


def gap_finding(df: pd.DataFrame, scenario: str) -> str:
    a, n = (an.key_measures(df[df.scenario.eq(s)])["median_gap_ms"] for s in (scenario, NORMAL))
    if a is None:
        return "This capture's clock is too coarse to measure packet gaps."
    if max(a, n) / min(a, n) < MIN_RATIO:
        return f"The typical gap stays close to normal: {ms(a)} compared with {ms(n)}."
    return f"The typical gap {'falls' if a < n else 'rises'} from {ms(n)} in normal traffic to {ms(a)} during {scenario}."


# --------------------------------------------------------------------------- page 3
def ranking_finding(rank: pd.DataFrame) -> str:
    steady = rank[rank.stands_out.eq(rank.recordings)]
    if steady.empty:
        return "No indicator stood out in every attack recording."
    return (f"{' and '.join(steady.label)} stood out in all {int(steady.recordings.iloc[0])} "
            "DoS and Replay recordings.")


def matrix_finding(m: pd.DataFrame) -> str:
    f, q = m[REPLAY_FLOOD], m[REPLAY_QUIET]
    if f.idxmax() == q.idxmax():
        return f"{BY_KEY[f.idxmax()].label} differs most in both forms of Replay."
    return (f"{BY_KEY[f.idxmax()].label} differs most in {REPLAY_FLOOD} ({f.max():.0f}%), "
            f"{BY_KEY[q.idxmax()].label} in {REPLAY_QUIET} ({q.max():.0f}%).")


# --------------------------------------------------------------------------- page 4
def replay_split(df: pd.DataFrame) -> dict:
    p = an.recording_profile(df)
    flood = p.loc[p.scenario.eq("Replay"), "disconnect_pct"].ge(an.FLOOD_THRESHOLD)
    return {"total": len(flood), "flood": int(flood.sum()), "quiet": int((~flood).sum())}


def recordings_finding(df: pd.DataFrame) -> str:
    s = replay_split(df)
    if not s["flood"] or not s["quiet"]:
        return "All Replay recordings show the same disconnect pattern."
    return ("Replay does not always produce a disconnect-command flood. Monitoring disconnect commands alone may "
            "therefore be insufficient.")


def versus_normal(value: float, normal: float) -> tuple[bool, str]:
    """(is it similar?, short label) for one typical value compared with the normal one."""
    ratio = value / normal
    if 1 / MIN_RATIO < ratio < MIN_RATIO:
        return True, "Close to normal"
    return False, f"{ratio:.1f} times longer" if ratio > 1 else f"{1 / ratio:.0f} times shorter"


def quiet_finding(df: pd.DataFrame) -> str:
    m = an.comparison_matrix(df, [NORMAL, REPLAY_QUIET])
    n, q = m.loc[NORMAL], m.loc[REPLAY_QUIET]
    gap, air = versus_normal(q.median_gap_ms, n.median_gap_ms)[0], versus_normal(q.median_airtime_us, n.median_airtime_us)[0]
    if gap and not air:
        return ("Quiet Replay can look normal in packet timing but differ in airtime reservation. This supports monitoring "
                "more than one indicator.")
    return "Quiet Replay does not combine normal timing with unusual airtime in this data."


def recommendations(df: pd.DataFrame) -> list[tuple[str, str]]:
    """(title, one short reason). Each is only included when the data supports it."""
    m = an.comparison_matrix(df, [NORMAL, DIRECT[0], REPLAY_FLOOD, REPLAY_QUIET])
    n, dos, flood, quiet = (m.loc[g] for g in m.index)
    out = []
    if dos.disconnect_pct - n.disconnect_pct >= MIN_POINTS:
        out.append(("Track disconnect commands",
                    f"{pct(n.disconnect_pct)} of normal traffic, {pct(dos.disconnect_pct)} of DoS traffic."))
    if not versus_normal(quiet.median_airtime_us, n.median_airtime_us)[0]:
        out.append(("Monitor airtime reservation",
                    f"Typically {quiet.median_airtime_us:.0f} µs in Quiet Replay, {n.median_airtime_us:.0f} µs in normal traffic."))
    if versus_normal(quiet.median_gap_ms, n.median_gap_ms)[0]:
        out.append(("Use packet timing as supporting evidence",
                    f"Quiet Replay ({ms(quiet.median_gap_ms)}) is close to normal ({ms(n.median_gap_ms)})."))
    if min(dos.disconnect_pct, flood.disconnect_pct) >= an.FLOOD_THRESHOLD:
        out.append(("Prepare a response for traffic floods",
                    f"DoS and {REPLAY_FLOOD} look alike: {pct(dos.disconnect_pct)} and {pct(flood.disconnect_pct)} disconnect commands."))
    out.append(("Establish a normal baseline", "Unusual traffic can only be judged against your own normal flights."))
    return out
