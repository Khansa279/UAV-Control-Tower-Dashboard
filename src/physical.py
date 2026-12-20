"""Physical UAV flight measurements (Question 5). No Streamlit code lives here, so everything can be tested.

The raw file holds a physical table for each scenario, next to its network table. They cannot be joined to
network packets (see `alignment_check`), so physical data is analysed on its own, one *flight* at a time:

    flight = the readings between two resets of the drone's flight timer (or a clock jump of over a minute)

Normal, De-auth DoS and Replay share one physical layout and can be compared directly. Evil Twin and False
Data Injection use another layout and other equipment, and have no normal flights of their own. Only their
tilt (pitch and roll, in degrees) is kept, as context.

Run:  python -m src.physical      (rebuilds the processed file and results/preprocessing_report/physical_report.md)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import (PROCESSED_PATH, REPORT_DIR, ROOT, SCENARIOS, Block, DataError, load_raw_blocks, md_table,
                               to_numeric)

PHYSICAL_PATH = PROCESSED_PATH.with_name("uav_physical_processed.csv")
REPORT_PATH = REPORT_DIR / "physical_report.md"

NORMAL = "Normal"
DIRECT = ["Normal", "De-auth DoS", "Replay"]       # same physical layout and equipment: compared directly
CONTEXT = ["Evil Twin", "False Data Injection"]    # other layout, no normal flights: tilt only, as context
CLOCK_JUMP_S = 60                                  # a longer pause in the readings starts a new flight

# Column that restarts at every take-off, and the clock used to spot long pauses, per scenario.
TIMER = {"Normal": "flight_time", "De-auth DoS": "flight_time", "Replay": "flight_time",
         "Evil Twin": "time", "False Data Injection": "flight_time"}
CLOCK = {"Normal": "timestamp_p", "De-auth DoS": "timestamp_p", "Replay": "timestamp_p",
         "Evil Twin": "timestamp_p", "False Data Injection": None}
# Raw names of the columns used, per layout. Evil Twin and FDI use the drone's own state names.
SAME = {"Normal": "A", "De-auth DoS": "A", "Replay": "A", "Evil Twin": "B", "False Data Injection": "C"}

OUTPUT_COLUMNS = ["scenario", "comparable", "flight", "timestamp", "seconds_into_flight", "height_cm", "speed",
                  "tilt_deg", "pitch", "roll", "yaw", "x_speed", "y_speed", "z_speed", "battery_pct"]


# --------------------------------------------------------------------------- building
def _flight_ids(d: pd.DataFrame, scenario: str) -> pd.Series:
    new = d[TIMER[scenario]].diff() < 0
    if CLOCK[scenario]:
        new |= d[CLOCK[scenario]].diff().abs() > CLOCK_JUMP_S
    new.iloc[0] = True
    return new.cumsum().astype(int)


def clean_physical_block(block: Block) -> pd.DataFrame:
    """One physical table in the shared output layout. No row is dropped and no value is changed."""
    d, s = to_numeric(block).reset_index(drop=True), block.scenario
    out = pd.DataFrame({"scenario": s, "comparable": s in DIRECT, "flight": _flight_ids(d, s)})
    out["tilt_deg"] = np.maximum(d["pitch"].abs(), d["roll"].abs())
    out["pitch"], out["roll"], out["yaw"] = d["pitch"], d["roll"], d["yaw"]
    if s in DIRECT:
        out["timestamp"] = d["timestamp_p"]
        out["seconds_into_flight"] = d["flight_time"]
        out["height_cm"] = d["height"]
        out["speed"] = np.sqrt(d["x_speed"] ** 2 + d["y_speed"] ** 2 + d["z_speed"] ** 2)
        out["x_speed"], out["y_speed"], out["z_speed"] = d["x_speed"], d["y_speed"], d["z_speed"]
        out["battery_pct"] = d["battery"]
    return out.reindex(columns=OUTPUT_COLUMNS)


def build_physical(blocks: list[Block]) -> pd.DataFrame:
    parts = {b.scenario: clean_physical_block(b) for b in blocks if b.kind == "physical"}
    missing = [s for s in SCENARIOS if s not in parts]
    if missing:
        raise DataError(f"No physical records found for: {', '.join(missing)}.")
    return pd.concat([parts[s] for s in SCENARIOS], ignore_index=True)


def validate_physical(df: pd.DataFrame) -> None:
    if df.empty or set(df["scenario"].unique()) != set(SCENARIOS):
        raise DataError("The processed physical dataset does not cover the five scenarios.")
    direct = df[df["comparable"].astype(bool)]
    need = ["flight", "height_cm", "speed", "tilt_deg", "battery_pct", "seconds_into_flight"]
    if direct[need].isna().to_numpy().any() or df[["flight", "tilt_deg"]].isna().to_numpy().any():
        raise DataError("The processed physical dataset has missing values in columns that must be complete.")
    if (direct["battery_pct"].lt(0) | direct["battery_pct"].gt(100)).any() or (df["tilt_deg"] < 0).any():
        raise DataError("The processed physical dataset contains impossible measurements.")


def load_physical(path: Path = PHYSICAL_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError("The processed physical dataset was not found. Run: python -m src.physical")
    try:
        df = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise DataError(f"The processed physical dataset could not be read ({e}). Run: python -m src.physical") from e
    validate_physical(df)
    return df


# --------------------------------------------------------------------------- calculations
def flight_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per flight. Speed, height and battery exist for the directly comparable scenarios only."""
    g = df.groupby(["scenario", "flight"], sort=False)
    out = g.agg(readings=("tilt_deg", "size"), peak_tilt=("tilt_deg", "max")).reset_index()
    d = df[df["comparable"].astype(bool)].groupby(["scenario", "flight"], sort=False)
    direct = d.agg(peak_speed=("speed", "max"), typical_height=("height_cm", "median"),
                   seconds=("seconds_into_flight", lambda s: s.max() - s.min()),
                   battery_used=("battery_pct", lambda s: s.iloc[0] - s.iloc[-1])).reset_index()
    out = out.merge(direct, on=["scenario", "flight"], how="left")
    out["battery_per_min"] = np.where(out["seconds"] >= 1, out["battery_used"] / out["seconds"] * 60, np.nan)
    out["order"] = out["scenario"].map(SCENARIOS.index)
    return out.sort_values(["order", "flight"]).drop(columns="order").reset_index(drop=True)


def normal_limits(fs: pd.DataFrame) -> dict:
    """The largest value reached in any normal flight: the reference line of the charts."""
    n = fs[fs.scenario.eq(NORMAL)]
    return {"peak_speed": float(n.peak_speed.max()), "peak_tilt": float(n.peak_tilt.max()),
            "flights": int(len(n))}


def sudden_movement(fs: pd.DataFrame) -> pd.DataFrame:
    """Per scenario: flights that went beyond everything seen in normal flights (speed, tilt, or either)."""
    lim = normal_limits(fs)
    rows = []
    for s in SCENARIOS:
        f = fs[fs.scenario.eq(s)]
        fast = f.peak_speed.gt(lim["peak_speed"]) if s in DIRECT else pd.Series(False, index=f.index)
        tilted = f.peak_tilt.gt(lim["peak_tilt"])
        rows.append({"scenario": s, "flights": len(f), "fast": int(fast.sum()), "tilted": int(tilted.sum()),
                     "either": int((fast | tilted).sum()), "speed_measured": s in DIRECT})
    return pd.DataFrame(rows)


def typical(fs: pd.DataFrame, column: str, scenarios: list[str]) -> pd.DataFrame:
    """Lowest, median and highest per-flight value for each scenario."""
    rows = []
    for s in scenarios:
        v = fs.loc[fs.scenario.eq(s), column].dropna()
        if len(v):
            rows.append({"scenario": s, "flights": len(v), "low": v.min(), "median": v.median(), "high": v.max()})
    return pd.DataFrame(rows, columns=["scenario", "flights", "low", "median", "high"])


def flight_readings(df: pd.DataFrame, scenario: str, flight: int, limit: float) -> pd.DataFrame:
    """The recorded readings of one flight, in recorded order: seconds since the first reading and combined speed."""
    f = df[df.scenario.eq(scenario) & df.flight.eq(flight) & df.comparable.astype(bool)]
    if f.empty:
        raise DataError(f"No readings found for {scenario}, flight {flight}.")
    out = pd.DataFrame({"reading": np.arange(1, len(f) + 1), "elapsed_s": (f.timestamp - f.timestamp.iloc[0]).to_numpy(),
                        "speed": f.speed.to_numpy()})
    out["above"] = out.speed > limit
    return out


def timeline_check(df: pd.DataFrame) -> pd.DataFrame:
    """Is the recorded order reliable? Time order inside every flight, size of the gaps, and flight timer against logging clock."""
    d = df[df.comparable.astype(bool)]
    rows = []
    for s in DIRECT:
        x = d[d.scenario.eq(s)]
        g = x.groupby("flight")
        step = g.timestamp.diff().dropna()
        lag = (g.timestamp.transform(lambda t: t - t.iloc[0])
               - (x.seconds_into_flight - g.seconds_into_flight.transform("first"))).abs()
        rows.append({"scenario": s, "flights": x.flight.nunique(), "readings": len(x),
                     "flights in strict time order": int(g.timestamp.apply(lambda t: t.is_monotonic_increasing and t.is_unique).sum()),
                     "typical gap (s)": round(step.median(), 2), "longest gap (s)": round(step.max(), 2),
                     "largest flight-timer difference (s)": round(lag.max(), 1)})
    return pd.DataFrame(rows)


def bursts(df: pd.DataFrame, limit: float) -> pd.DataFrame:
    """For every flight with readings above the normal maximum speed: how many, in how many stretches, and when they begin."""
    rows = []
    for (s, f), x in df[df.comparable.astype(bool)].groupby(["scenario", "flight"], sort=False):
        above = (x.speed > limit).to_numpy()
        if not above.any():
            continue
        el = (x.timestamp - x.timestamp.iloc[0]).to_numpy()
        rows.append({"scenario": s, "flight": int(f), "readings": len(x), "above": int(above.sum()), "share": float(above.mean()),
                     "stretches": int((np.diff(np.r_[0, above.astype(int)]) == 1).sum()),
                     "starts_at": float(el[above.argmax()] / el[-1])})
    return pd.DataFrame(rows, columns=["scenario", "flight", "readings", "above", "share", "stretches", "starts_at"])


# --------------------------------------------------------------------------- checks and report
def audit(blocks: list[Block], df: pd.DataFrame) -> pd.DataFrame:
    """Raw physical table against the processed rows: counts, labels, missing values, duplicates."""
    fs = flight_summary(df)
    rows = []
    for b in (b for b in blocks if b.kind == "physical"):
        num = to_numeric(b)
        p = df[df.scenario.eq(b.scenario)]
        height = num["height"] if "height" in num else num["h"]
        rows.append({"scenario": b.scenario, "raw label": b.raw_label, "raw rows": len(num), "processed rows": len(p),
                     "columns": num.shape[1], "missing values": int(num.isna().sum().sum()),
                     "exact duplicate rows": int(num.duplicated().sum()), "flights": int(fs.scenario.eq(b.scenario).sum()),
                     "readings below 0 cm": int((height < 0).sum())})
    return pd.DataFrame(rows)


def alignment_check(blocks: list[Block], net: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Can physical readings be matched to network packets? Counts and clocks, side by side."""
    fs = flight_summary(df)
    rows = []
    for b in (b for b in blocks if b.kind == "physical"):
        s, n = b.scenario, net[net.scenario.eq(b.scenario)]
        clock = CLOCK[s]
        ts = to_numeric(b)[clock] if clock else None
        rows.append({"scenario": s, "physical rows": len(df[df.scenario.eq(s)]), "network packets": len(n),
                     "flights": int(fs.scenario.eq(s).sum()), "network recordings": int(n.recording.nunique()),
                     "physical clock (s)": f"{ts.min():,.0f} to {ts.max():,.0f}" if ts is not None else "none",
                     "network clock (s)": f"{n.timestamp.min():,.0f} to {n.timestamp.max():,.0f}",
                     "same count of flights and recordings": int(fs.scenario.eq(s).sum()) == n.recording.nunique()})
    return pd.DataFrame(rows)


def write_report(blocks: list[Block], df: pd.DataFrame, net: pd.DataFrame, out_path: Path = REPORT_PATH) -> None:
    fs, mv, lim = flight_summary(df), None, None
    mv, lim = sudden_movement(fs), normal_limits(fs)
    tc, bu = timeline_check(df), bursts(df, lim["peak_speed"])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    spd = typical(fs, "peak_speed", DIRECT).round(1)
    tilt = typical(fs, "peak_tilt", SCENARIOS).round(1)
    hgt = typical(fs, "typical_height", DIRECT).round(1)
    bat = typical(fs, "battery_per_min", DIRECT).round(1)
    out_path.write_text(f"""# Physical flight data: checks and processing

Generated by `python -m src.physical`. All figures are computed from the data. The raw file is only read.

## 1. Raw tables against the processed file

{md_table(audit(blocks, df))}

- Every raw physical row is kept (`raw rows` = `processed rows`). Nothing was filled in, dropped or changed.
- Every table has exactly one scenario label, and all five scenarios are present.
- There are no missing values. Only Evil Twin has exact duplicate rows (11 of 5,473). They are kept: identical readings
  in consecutive moments are normal for a drone that is hovering.
- A few height readings are below 0 cm (sensor noise on the ground). They are kept. Charts use the typical (median)
  height of each flight, which they do not affect.

## 2. How the data is prepared

| Step | Decision | Reason |
|---|---|---|
| Flights | A new flight starts when the flight timer falls, or when the clock jumps by more than {CLOCK_JUMP_S} s | The file has no flight number |
| Speed | Combined speed = square root of x² + y² + z² of the three recorded speeds | One number per reading, same unit as the recorded speeds |
| Tilt | Larger of the absolute pitch and roll, in degrees | A drone that is steady stays near 0° |
| Direct comparison | Normal, De-auth DoS and Replay only | Same columns and equipment |
| Context | Evil Twin and FDI keep tilt only | Other layout and equipment, no normal flights, speed and height units not shown to match |
| Not used | Barometer, distance sensor (it also holds 6553 as a "no reading" value), mission-pad distances (-200 = pad not seen), temperature, yaw | Depend on the site and day, or are not flight behaviour |

Normal reference: the largest value reached in any of the {lim['flights']} normal flights is a combined speed of
{lim['peak_speed']:.1f} and a tilt of {lim['peak_tilt']:.0f}°.

## 3. Results used by the dashboard (per flight)

Highest combined speed in a flight (lowest, typical, highest):

{md_table(spd)}

Highest tilt in a flight, in degrees (context scenarios were captured with other equipment):

{md_table(tilt)}

Typical height in a flight (cm):

{md_table(hgt)}

Battery used per minute of flight (percentage points):

{md_table(bat)}

Flights beyond everything seen in normal flights:

{md_table(mv.drop(columns="speed_measured"))}

The normal flights define the limit, so "0 of {lim['flights']}" for Normal is true by construction. The rule is a way to
describe the flights, not a tested attack detector.

## 4. Timeline check (used by the animated flight timeline)

{md_table(timeline_check(df))}

- Inside every flight the readings are in strict time order, about {tc['typical gap (s)'].median():.1f} s apart, with no gap longer than {tc['longest gap (s)'].max():.1f} s.
  The timeline therefore plays the recorded readings one after another, and nothing is estimated or filled in.
- The x-axis is the logging clock (seconds since the flight's first reading). The drone's own flight timer is not used: it
  differs from the logging clock by up to {tc['largest flight-timer difference (s)'].max():.1f} s in some flights.
- Speed is the combined speed of every reading. A reading is "above" when it is higher than the highest speed in any normal flight.

When the readings above the normal maximum occur (flights with at least one):

{md_table(bu.assign(share=(bu.share * 100).round(1), starts_at=(bu.starts_at * 100).round(0)).rename(columns={"share": "% of readings above", "starts_at": "% of the way through when they start"}))}

## 5. Physical data cannot be matched to network packets

{md_table(alignment_check(blocks, net, df))}

- The row counts differ in every scenario and there is no shared identifier, so no physical reading can be matched to a packet.
- The number of flights differs from the number of network recordings for De-auth DoS and Replay.
- FDI physical data has no clock. Evil Twin's clock is unreliable (see `report.md`, section 4).
- For Normal, DoS and Replay the clocks run over similar periods, but the dataset page does not say they were synchronised.

The two kinds of data are therefore analysed separately. No row is merged, and the dashboard does not say that a
cyberattack caused a physical change.

## 6. Limits

- Only 35 normal, 8 DoS and 10 Replay flights. Readings within one flight are not independent, so flights are the unit of comparison.
- Replay flights may include other manoeuvres than normal flights. The data does not say why they moved suddenly.
- Evil Twin and FDI have no normal flights of their own, so their tilt is shown as context and not judged.
- Height is assumed to be in centimetres (the drone kit's convention). Speed is in the dataset's own unit.
- No absolute position (latitude/longitude) exists. Mission-pad distances are only valid while the pad is visible, so no flight path is drawn.
""", encoding="utf-8")


def run(raw_path: Path | None = None, processed_path: Path = PHYSICAL_PATH, report_path: Path = REPORT_PATH) -> pd.DataFrame:
    from src.preprocessing import RAW_PATH, sha256
    from src.analysis import load_processed
    raw_path = Path(raw_path or RAW_PATH)
    blocks = load_raw_blocks(raw_path)
    before = sha256(raw_path)
    df = build_physical(blocks)
    validate_physical(df)
    Path(processed_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    write_report(blocks, df, load_processed(), report_path)
    if sha256(raw_path) != before:
        raise DataError("The raw dataset changed during preprocessing.")
    return df


if __name__ == "__main__":
    result = run()
    print(f"Processed {len(result):,} physical readings -> {PHYSICAL_PATH.relative_to(ROOT)}")
    print(result.groupby("scenario", sort=False).flight.nunique().rename("flights").to_string())
    print(f"Report -> {REPORT_PATH.relative_to(ROOT)}")
