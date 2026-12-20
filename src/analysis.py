"""All calculations behind the dashboard. No Streamlit code lives here, so everything can be tested.

The one score used throughout is the *difference score*:

    Sort the packets of two groups into the same categories and compare the percentages.
    The score is the share of packets that would have to move to another category for the two
    groups to look the same.  0% = identical pattern, 100% = nothing in common.

(Statisticians call it total variation distance.) It works for both measurements, after grouping
them into readable ranges, and categories, so every indicator is judged on the same scale.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import (MESSAGE_TYPES, PROCESSED_PATH, PURPOSES, SCENARIOS, DataError,
                               validate_processed)

NORMAL = "Normal"
ATTACKS = [s for s in SCENARIOS if s != NORMAL]
DIRECT = ["De-auth DoS", "Replay"]              # same capture setup as Normal
CONTEXT = ["Evil Twin", "False Data Injection"]  # separate setups, no normal baseline of their own

REPLAY_FLOOD = "Replay with Flood"
REPLAY_QUIET = "Quiet Replay"
FLOOD_THRESHOLD = 50.0  # % of disconnect commands; recordings are either 0% or above 70%


@dataclass(frozen=True)
class Indicator:
    key: str
    label: str
    column: str
    unit: str
    why: str
    edges: tuple | None = None   # numeric range limits, or None for a category
    levels: tuple = ()
    all_setups: bool = True      # can it be measured in the Evil Twin and FDI captures?


INDICATORS = [
    Indicator("gap", "Time Between Packets", "gap_ms", "ms",
              "How quickly packets follow each other.",
              (-np.inf, 1, 5, 20, 100, np.inf),
              ("Under 1 ms", "1–5 ms", "5–20 ms", "20–100 ms", "Over 100 ms"), all_setups=False),
    Indicator("size", "Packet Size", "packet_size_bytes", "bytes",
              "Whether packets are short control messages or carry real content.",
              (-np.inf, 40, 120, np.inf),
              ("Up to 40 bytes", "41–120 bytes", "Over 120 bytes")),
    Indicator("message", "Wi-Fi Message Type", "message_type", "",
              "What the network is busy doing, such as moving data or sending disconnect commands.",
              None, tuple(MESSAGE_TYPES)),
    Indicator("airtime", "Airtime Reservation", "airtime_us", "µs",
              "How long each packet asks to keep the radio channel.",
              (-np.inf, 50, 100, 200, np.inf),
              ("Up to 50 µs", "51–100 µs", "101–200 µs", "Over 200 µs")),
    Indicator("purpose", "Traffic Purpose", "traffic_purpose", "",
              "What the packets are for, such as drone status updates or commands.",
              None, tuple(PURPOSES), all_setups=False),
    Indicator("payload", "Data Carried per Packet", "payload_bytes", "bytes",
              "How much useful content each packet delivers.",
              (-np.inf, 0, 50, np.inf),
              ("None", "1–50 bytes", "Over 50 bytes")),
]
BY_KEY = {i.key: i for i in INDICATORS}


# --------------------------------------------------------------------------- data
def load_processed(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError("The processed dataset was not found. Run: python -m src.preprocessing")
    try:
        df = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise DataError(f"The processed dataset could not be read ({e}). Run: python -m src.preprocessing") from e
    validate_processed(df)
    return df


def recording_profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per recording, with the few measures that describe its behaviour."""
    g = df.groupby(["scenario", "recording"], sort=False)
    out = g.agg(packets=("message_type", "size"), median_gap_ms=("gap_ms", "median"),
                median_size=("packet_size_bytes", "median"),
                disconnect_pct=("message_type", lambda s: s.eq("Disconnect command").mean() * 100)).reset_index()
    out["order"] = out["scenario"].map(SCENARIOS.index)
    return out.sort_values(["order", "recording"]).drop(columns="order").reset_index(drop=True)


def disconnect_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Share of disconnect commands in normal, DoS and the two kinds of Replay traffic."""
    rows = []
    for g in (NORMAL, REPLAY_QUIET, DIRECT[0], REPLAY_FLOOD):
        d = df[df["behaviour"].eq(g)]
        per = d.groupby("recording").message_type.agg(lambda s: s.eq("Disconnect command").mean() * 100)
        rows.append((g, len(per), d.message_type.eq("Disconnect command").mean() * 100, per.min(), per.max()))
    return pd.DataFrame(rows, columns=["group", "recordings", "percent", "low", "high"])


def add_behaviour_group(df: pd.DataFrame) -> pd.DataFrame:
    """Split Replay recordings by whether a disconnect flood is present in them."""
    p = recording_profile(df)
    flood = set(p.loc[p.scenario.eq("Replay") & p.disconnect_pct.ge(FLOOD_THRESHOLD), "recording"])
    is_replay = df["scenario"].eq("Replay")
    return df.assign(behaviour=np.where(is_replay, np.where(df["recording"].isin(flood), REPLAY_FLOOD, REPLAY_QUIET),
                                        df["scenario"]))


# --------------------------------------------------------------------------- question 1
def overview_kpis(df: pd.DataFrame) -> dict:
    n, normal = len(df), int(df["traffic_group"].eq("Normal").sum())
    return {"total": n, "normal": normal, "attack": n - normal,
            "normal_pct": normal / n * 100, "attack_pct": (n - normal) / n * 100,
            "attack_categories": int(df.loc[df["traffic_group"].eq("Attack"), "scenario"].nunique()),
            "recordings": int(df.groupby(["scenario", "recording"]).ngroups)}


def scenario_counts(df: pd.DataFrame) -> pd.DataFrame:
    c = df["scenario"].value_counts().reindex(SCENARIOS, fill_value=0)
    rec = df.groupby("scenario")["recording"].nunique().reindex(SCENARIOS, fill_value=0)
    return pd.DataFrame({"scenario": c.index, "packets": c.to_numpy(), "percent": c.to_numpy() / len(df) * 100,
                         "recordings": rec.to_numpy()})


# --------------------------------------------------------------------------- question 2
def grouped(df: pd.DataFrame, ind: Indicator) -> pd.Series:
    """Indicator values as readable categories (missing stays missing)."""
    s = df[ind.column]
    if ind.edges is None:
        return pd.Series(pd.Categorical(s, categories=list(ind.levels)), index=df.index)
    return pd.cut(s, list(ind.edges), labels=list(ind.levels))


def mix(df: pd.DataFrame, ind: Indicator) -> pd.Series:
    """Percentage of packets in each category. Empty when the indicator was not measured."""
    v = grouped(df, ind).dropna()
    if v.empty:
        return pd.Series(dtype=float)
    return v.value_counts(normalize=True).reindex(list(ind.levels), fill_value=0) * 100


def mix_table(df: pd.DataFrame, ind: Indicator, scenarios: list[str], by: str = "scenario") -> pd.DataFrame:
    rows = [pd.DataFrame({"group": s, "level": m.index, "percent": m.to_numpy()})
            for s in scenarios if not (m := mix(df[df[by].eq(s)], ind)).empty]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["group", "level", "percent"])


def spread(df: pd.DataFrame, column: str, scenarios: list[str]) -> pd.DataFrame:
    """Box-plot numbers from every packet: middle half, median, and the 5th to 95th percentile."""
    rows = []
    for s in scenarios:
        v = df.loc[df["scenario"].eq(s), column].dropna()
        if len(v):
            q = v.quantile([.05, .25, .5, .75, .95]).to_numpy()
            rows.append(dict(zip(["scenario", "p5", "q1", "median", "q3", "p95", "n"], [s, *q, len(v)])))
    return pd.DataFrame(rows, columns=["scenario", "p5", "q1", "median", "q3", "p95", "n"])


def key_measures(df: pd.DataFrame) -> dict:
    """The headline measures of one group of packets. None = cannot be measured for this group."""
    if df.empty:
        raise DataError("No packets match this selection.")
    gap = df["gap_ms"].dropna()
    purpose = mix(df, BY_KEY["purpose"])
    return {"packets": len(df),
            "disconnect_pct": float(df["message_type"].eq("Disconnect command").mean() * 100),
            "data_pct": float(df["message_type"].eq("Data transfer").mean() * 100),
            "median_size": float(df["packet_size_bytes"].median()),
            "median_gap_ms": float(gap.median()) if len(gap) else None,
            "median_airtime_us": float(df["airtime_us"].median()),
            "small_pct": float(df["packet_size_bytes"].le(40).mean() * 100),
            "mid_airtime_pct": float(mix(df, BY_KEY["airtime"])["101–200 µs"]),
            "status_updates_pct": float(purpose["Drone status updates"]) if len(purpose) else None}


# --------------------------------------------------------------------------- question 3
def difference_score(a: pd.DataFrame, b: pd.DataFrame, ind: Indicator) -> float | None:
    """0 = same pattern, 100 = nothing in common. None when either side was not measured."""
    pa, pb = mix(a, ind), mix(b, ind)
    if pa.empty or pb.empty:
        return None
    return float((pa - pb).abs().sum() / 2)


def score_matrix(df: pd.DataFrame, groups: list[str], by: str = "behaviour") -> pd.DataFrame:
    base = df[df["scenario"].eq(NORMAL)]
    return pd.DataFrame({g: {i.key: difference_score(df[df[by].eq(g)], base, i) for i in INDICATORS}
                         for g in groups}, dtype=float)


def recording_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Difference score of every directly comparable recording against normal traffic.

    A normal recording is compared with the *other* normal recordings, which shows how much
    normal flights differ among themselves.
    """
    base = df[df["scenario"].eq(NORMAL)]
    rows = []
    for (s, r), g in df[df["scenario"].isin([NORMAL, *DIRECT])].groupby(["scenario", "recording"]):
        ref = base[base["recording"].ne(r)] if s == NORMAL else base
        rows += [{"scenario": s, "recording": r, "key": i.key, "score": difference_score(g, ref, i)} for i in INDICATORS]
    return pd.DataFrame(rows)


def rank_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Rank indicators on the attacks that share a capture setup with normal traffic.

    score         average of the De-auth DoS and Replay difference scores (each attack counts equally)
    stands_out    attack recordings that differ from normal more than any normal recording does
    priority      High:     score of at least 50% and at least half of the recordings stand out
                  Moderate: one of the two conditions is met
                  Low:      neither
    """
    m = score_matrix(df, DIRECT, by="scenario")
    rec = recording_scores(df)
    limit = rec[rec.scenario.eq(NORMAL)].groupby("key")["score"].max()
    att = rec[rec.scenario.ne(NORMAL)]
    out = pd.DataFrame({"key": m.index, "label": [BY_KEY[k].label for k in m.index],
                        **{s: m[s].to_numpy() for s in DIRECT}, "score": m.mean(axis=1).to_numpy()})
    out["normal_limit"] = out["key"].map(limit)
    out["stands_out"] = [int((att[att.key.eq(k)].score > limit[k]).sum()) for k in out["key"]]
    out["recordings"] = [int(att.key.eq(k).sum()) for k in out["key"]]
    out["priority"] = [priority(s, n / t) for s, n, t in zip(out.score, out.stands_out, out.recordings)]
    return out.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)


def priority(score: float, share: float) -> str:
    return ["Low", "Moderate", "High"][int(score >= 50) + int(share >= .5)]


# --------------------------------------------------------------------------- question 4
def comparison_matrix(df: pd.DataFrame, groups: list[str], by: str = "behaviour") -> pd.DataFrame:
    return pd.DataFrame({g: key_measures(df[df[by].eq(g)]) for g in groups}).T


def similarity(df: pd.DataFrame, a: str, b: str, by: str = "behaviour") -> float:
    """Average difference score between two groups over every indicator both have."""
    s = [difference_score(df[df[by].eq(a)], df[df[by].eq(b)], i) for i in INDICATORS]
    return float(np.mean([x for x in s if x is not None]))
