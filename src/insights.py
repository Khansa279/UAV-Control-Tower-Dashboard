"""Turns calculated results into one-sentence findings and recommendations.

Every number comes from src.analysis. A difference is only reported when it is large enough to
matter (see the thresholds). Longer explanations live in Presentation_Guide.docx.
"""
from __future__ import annotations

import pandas as pd

from src import analysis as an
from src import physical as ph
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


# --------------------------------------------------------------------------- page 5 (physical behaviour)
def _beyond(mv: pd.DataFrame, column: str) -> tuple[list[str], list[str]]:
    """(attacks with flights beyond the normal range, attacks without), for the directly comparable attacks."""
    m = mv.set_index("scenario")
    attacks = [s for s in ph.DIRECT if s != NORMAL]
    return [s for s in attacks if m.loc[s, column]], [s for s in attacks if not m.loc[s, column]]


def speed_finding(fs: pd.DataFrame) -> str:
    mv, lim = ph.sudden_movement(fs), ph.normal_limits(fs)
    hit, calm = _beyond(mv, "fast")
    if not hit:
        return "No attack flight moved faster than the fastest normal flight."
    m = mv.set_index("scenario")
    parts = " and ".join(f"{m.loc[s, 'fast']} of {m.loc[s, 'flights']} {s} flights" for s in hit)
    peak = fs[fs.scenario.isin(hit)].peak_speed.max()
    text = f"{parts} moved faster than any normal flight (up to {peak:.0f}, against {lim['peak_speed']:.0f})."
    return text + (f" {' and '.join(calm)} stayed in the normal range." if calm else "")


def tilt_finding(fs: pd.DataFrame) -> str:
    mv, lim = ph.sudden_movement(fs), ph.normal_limits(fs)
    hit, _ = _beyond(mv, "tilted")
    if not hit:
        return "No attack flight tilted more than the most tilted normal flight."
    m = mv.set_index("scenario")
    parts = " and ".join(f"{m.loc[s, 'tilted']} of {m.loc[s, 'flights']} {s} flights" for s in hit)
    peak = fs[fs.scenario.isin(hit)].peak_tilt.max()
    text = f"{parts} tilted more than any normal flight (up to {peak:.0f}°, against {lim['peak_tilt']:.0f}°)."
    context = [s for s in ph.CONTEXT if m.loc[s, "tilted"]]
    return text + (f" {' and '.join(context)} did once too, with other equipment." if context else "")


def timeline_finding(r: pd.DataFrame, scenario: str, flight: int, limit: float) -> str:
    """What the selected flight's recorded readings show, in one sentence."""
    n, above = len(r), r[r.above]
    if above.empty:
        return f"{scenario} flight {flight}: none of its {n} readings went above the normal maximum speed ({limit:.0f})."
    return (f"{scenario} flight {flight}: {len(above)} of {n} readings ({len(above) / n:.0%}) went above the normal maximum "
            f"speed ({limit:.0f}), from {above.elapsed_s.iloc[0]:.0f} s until {above.elapsed_s.iloc[-1]:.0f} s of {r.elapsed_s.iloc[-1]:.0f} s.")


def burst_finding(b: pd.DataFrame) -> str:
    """When readings above the normal maximum occur, across all flights that have any."""
    if b.empty:
        return "No flight had readings above the normal maximum speed."
    names = " and ".join(b.scenario.unique())
    stretch = ("in one stretch" if (b.stretches == 1).all() else "in short stretches")
    return (f"In {len(b)} {names} flights, {b.share.min():.0%} to {b.share.max():.0%} of readings went above the normal maximum, "
            f"{stretch} that began {b.starts_at.min():.0%} to {b.starts_at.max():.0%} of the way through the flight.")


def physical_cards(fs: pd.DataFrame, b: pd.DataFrame) -> list[tuple[str, str]]:
    """(title, one short reason) for what the flights showed. Each card states only what the data shows."""
    m = ph.sudden_movement(fs).set_index("scenario")
    out = []
    for s in ph.DIRECT[1:]:
        r = m.loc[s]
        out.append((f"{s}: sudden movements" if r.either else f"{s}: flights looked normal",
                    f"{r.either} of {r.flights} flights went beyond the normal range in speed or tilt." if r.either
                    else f"All {r.flights} flights stayed within the normal range for speed and tilt."))
    out.append(("When it happens", burst_finding(b) if not b.empty else "No flight went above the normal maximum speed."))
    hit = [s for s in ph.CONTEXT if m.loc[s, "either"]]
    out.append(("Evil Twin and FDI: not judged",
                "Other equipment, no normal flights of their own."
                + (f" {hit[0]} had one flight that tilted sharply." if hit else "")))
    return out


def physical_recommendation_card(fs: pd.DataFrame) -> tuple[str, str]:
    """Recommendation card for the Business Insights page, supported by the flight comparison."""
    m = ph.sudden_movement(fs).set_index("scenario")
    hit = [s for s in ph.DIRECT[1:] if m.loc[s, "either"]]
    calm = [s for s in ph.DIRECT[1:] if not m.loc[s, "either"]]
    if not hit:
        return ("Flight measurements did not separate attacks", "No attack flight went beyond the normal range in speed or tilt.")
    parts = [f"{m.loc[x, 'either']} of {m.loc[x, 'flights']} {x} flights" for x in (hit[0], *calm[:1])]
    return ("Watch flight speed and tilt", f"Unusual speed or tilt: {', '.join(parts)}.")

