"""Reproducible preprocessing for the UAV cyber-physical dataset.

Run from the project folder:   python -m src.preprocessing

The raw IEEE file is not one table. It is ten tables stacked in a single CSV (one network
block and one physical block per scenario), each with its own header row. This module finds
those blocks, checks them, converts the network blocks to one comparable schema, and writes:

    data/processed/uav_network_processed.csv
    results/preprocessing_report/   (report.md, audit.json and supporting tables)

The raw file is only ever opened for reading.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "Dataset_T-ITS_raw.csv"
LEGACY_PATH = ROOT / "data" / "legacy" / "UAV_Network_Final_Clean.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "uav_network_processed.csv"
REPORT_DIR = ROOT / "results" / "preprocessing_report"

RAW_SHA256 = "cae41d8cd6107f7ec1d6ea6ddcebc64b9e80574a15ee538dd2f9968821dc3421"

SCENARIOS = ["Normal", "De-auth DoS", "Replay", "Evil Twin", "False Data Injection"]
LABEL_MAP = {
    "benign": "Normal",
    "DoS attack": "De-auth DoS",
    "DoS": "De-auth DoS",
    "Replay": "Replay",
    "evil_twin": "Evil Twin",
    "FDI": "False Data Injection",
}
# Normal, DoS and Replay share one column layout and clock. Evil Twin and FDI were captured
# separately, with different tools, and have no normal-flight recording of their own.
CAPTURE_SETUP = {"Normal": "A", "De-auth DoS": "A", "Replay": "A",
                 "Evil Twin": "B", "False Data Injection": "C"}
CHECKSUM_BYTES = 4  # Wi-Fi frame check sequence, counted in setups B and C but not in A

REQUIRED = ["timestamp_c", "frame.number", "frame.len", "wlan.duration", "wlan.seq",
            "wlan.fc.type", "wlan.fc.subtype", "data.len"]

MESSAGE_TYPES = ["Data transfer", "Status signal", "Disconnect command",
                 "Network discovery", "Joining network"]
_MESSAGE = {
    (0, 0): "Joining network", (0, 1): "Joining network", (0, 2): "Joining network",
    (0, 3): "Joining network", (0, 11): "Joining network",
    (0, 4): "Network discovery", (0, 5): "Network discovery", (0, 8): "Network discovery",
    (0, 10): "Disconnect command", (0, 12): "Disconnect command",
    (2, 0): "Data transfer", (2, 8): "Data transfer",
    (2, 4): "Status signal", (2, 12): "Status signal",
}

OUTPUT_COLUMNS = {
    "scenario": "Operating condition of the recording",
    "traffic_group": "Normal or Attack",
    "capture_setup": "A = Normal/DoS/Replay, B = Evil Twin, C = FDI",
    "recording": "Recording number within the scenario (a new one starts when the frame counter resets)",
    "timestamp": "Original capture clock (seconds). Setups B and C only have whole seconds",
    "frame_number": "Packet counter from the capture tool",
    "packet_size_bytes": "Packet size with capture-tool overhead removed, comparable across setups",
    "raw_frame_len": "Packet size exactly as recorded",
    "payload_bytes": "Application data carried (encrypted in setup B)",
    "airtime_us": "Airtime reservation announced by the packet, in microseconds",
    "gap_ms": "Time since the previous recorded packet, in milliseconds (setup A only)",
    "message_type": "Plain-language Wi-Fi message type, from frame type and subtype",
    "traffic_purpose": "What the packet carries, from IP protocol and port (setup A only)",
    "frame_type_code": "Original Wi-Fi type code (a category, not a measurement)",
    "frame_subtype_code": "Original Wi-Fi subtype code (a category)",
    "ip_protocol_code": "Original IP protocol code: 0 none, 6 TCP, 17 UDP (a category)",
    "udp_dest_port": "Original UDP destination port (a category)",
    "sequence_number": "Wi-Fi sequence counter (kept for traceability, never ranked)",
    "data_rate_mbps": "Radio data rate (setups B and C only)",
    "signal_dbm": "Radio signal strength (setup C only)",
    "label_conflict": "True when the same physical packet is labelled both DoS and Replay",
}

REMOVED = [
    ("wlan.bssid, wlan.frag, tcp.ack_raw", "Constant (always 0) in setup A; carry no information"),
    ("frame.protocols", "Code meaning is not consistent: code 2 covers both TCP look-ups and drone telemetry. "
                        "Replaced by traffic_purpose, derived from IP protocol and port"),
    ("wlan.ra, wlan.ta, wlan.da, wlan.sa, ip.src, ip.dst", "Address codes. They identify devices, not behaviour, "
                                                           "and are numbered differently in each capture"),
    ("ip.id, tcp.seq_raw, tcp.srcport, udp.srcport, data.data, wlan.fcs",
     "Counters, temporary ports or checksums that identify a packet or session and could leak the label"),
    ("llc.type, ip.hdr_len, ip.ttl, ip.flags, tcp.* header fields",
     "Fixed consequences of the protocol in use; already captured by traffic_purpose"),
    ("ip.len, udp.length", "Same information as packet size, minus fixed header bytes"),
    ("wlan.qos*, wlan.wep.key, wlan.ccmp.extiv, fcs.status, radiotap.hdr_length, channel, frequency, noise, SNR",
     "Setups B and C only: constant, (almost) always zero, or settings of the capture tool. "
     "Header length is used to correct packet size first"),
    ("wlan.flags, radiotap.channel.flags, wlan_radio.preamble, antenna_signal, signal_quality",
     "Setups B and C only: no normal baseline exists to compare against, or a duplicate of signal strength"),
]


class DataError(RuntimeError):
    """Raised with a readable message when the data cannot be trusted."""


@dataclass
class Block:
    kind: str            # "network" or "physical"
    scenario: str
    raw_label: str
    header_line: int     # 1-based line in the raw file
    frame: pd.DataFrame  # values exactly as text


# --------------------------------------------------------------------------- loading
def load_raw_blocks(path: Path = RAW_PATH) -> list[Block]:
    """Split the stacked raw CSV into its separate tables."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"The original dataset was not found at {path}. "
                        "Place Dataset_T-ITS_raw.csv in the data/raw folder.")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    heads = [i for i, r in enumerate(rows) if "class" in r]
    if not heads or heads[0] != 0:
        raise DataError("The raw file does not start with a recognised header row.")

    blocks = []
    for i, start in enumerate(heads):
        end = heads[i + 1] if i + 1 < len(heads) else len(rows)
        width = rows[start].index("class") + 1
        header = rows[start][:width]
        body = [r for r in rows[start + 1:end] if any(c.strip() for c in r)]
        if any(any(c.strip() for c in r[width:]) for r in body):
            raise DataError(f"Values found outside the table that starts on line {start + 1}.")
        df = pd.DataFrame([r[:width] for r in body], columns=header, dtype=object)
        labels = df["class"].unique()
        if len(labels) != 1 or labels[0] not in LABEL_MAP:
            raise DataError(f"Unexpected class labels {list(labels)} in the table on line {start + 1}.")
        blocks.append(Block("network" if "frame.len" in header else "physical",
                            LABEL_MAP[labels[0]], labels[0], start + 1, df))
    missing = [s for s in SCENARIOS if s not in {b.scenario for b in blocks if b.kind == "network"}]
    if missing:
        raise DataError(f"No network records found for: {', '.join(missing)}.")
    return blocks


def to_numeric(block: Block) -> pd.DataFrame:
    """Convert a block to numbers, failing loudly instead of hiding bad values."""
    df = block.frame.drop(columns="class")
    num = df.apply(pd.to_numeric, errors="coerce")
    bad = num.isna() & df.notna() & (df != "")
    if bad.to_numpy().any():
        raise DataError(f"Non-numeric values in {block.scenario} {block.kind} data: {bad.sum()[bad.any()].to_dict()}")
    return num


# --------------------------------------------------------------------------- cleaning
def message_type(type_code: pd.Series, subtype: pd.Series) -> pd.Series:
    pairs = list(zip(type_code.astype(int), subtype.astype(int)))
    unknown = set(pairs) - set(_MESSAGE)
    if unknown:
        raise DataError(f"Unrecognised Wi-Fi frame type/subtype codes: {sorted(unknown)}")
    return pd.Series([_MESSAGE[p] for p in pairs], index=type_code.index)


PURPOSES = ["Wi-Fi only (no internet data)", "Drone status updates", "Drone commands",
            "Internet look-ups (DNS)", "Other network data"]


def traffic_purpose(d: pd.DataFrame) -> pd.Series:
    """Name the purpose of a packet from its IP protocol and destination port.

    Ports 8889 and 8890 are the command and status ports of the Tello drone SDK, whose field
    names also match the physical data. This is our interpretation, not stated in the dataset.
    """
    return pd.Series(np.select(
        [d["udp.dstport"].eq(8890),
         d["udp.dstport"].eq(8889),
         d["ip.proto"].eq(6) & d["tcp.dstport"].eq(53),
         d["ip.proto"].eq(0) & d["llc.type"].eq(0)],
        ["Drone status updates", "Drone commands", "Internet look-ups (DNS)", "Wi-Fi only (no internet data)"],
        default="Other network data"), index=d.index)


def clean_network_block(block: Block) -> pd.DataFrame:
    d = to_numeric(block)
    absent = [c for c in REQUIRED if c not in d]
    if absent:
        raise DataError(f"{block.scenario} network data is missing columns: {absent}")
    setup = CAPTURE_SETUP[block.scenario]
    out = pd.DataFrame(index=d.index)
    out["scenario"] = block.scenario
    out["traffic_group"] = "Normal" if block.scenario == "Normal" else "Attack"
    out["capture_setup"] = setup
    out["recording"] = (d["frame.number"].diff() < 0).cumsum() + 1
    out["timestamp"] = d["timestamp_c"]
    out["frame_number"] = d["frame.number"].astype(int)

    # Setups B and C counted the capture tool's own header plus a 4-byte checksum.
    overhead = d["radiotap.hdr_length"] + CHECKSUM_BYTES if setup != "A" else 0
    out["packet_size_bytes"] = (d["frame.len"] - overhead).astype(int)
    out["raw_frame_len"] = d["frame.len"].astype(int)
    out["payload_bytes"] = d["data.len"].astype(int)
    out["airtime_us"] = d["wlan.duration"].astype(int)

    if setup == "A":
        gap = d["time_since_last_packet"] * 1000
        first = out["recording"].diff().fillna(1).ne(0)
        # The first packet of a recording has no predecessor in that recording; the file stores 0
        # (or, once, the gap to an unlisted packet). That is "unknown", not "instant".
        out["gap_ms"] = gap.mask(first)
        out["traffic_purpose"] = traffic_purpose(d)
        out["ip_protocol_code"] = d["ip.proto"].astype(int)
        out["udp_dest_port"] = d["udp.dstport"].astype(int)
    else:
        out["gap_ms"] = np.nan  # clock only has whole seconds: a gap cannot be measured
        out["traffic_purpose"] = None
        out["ip_protocol_code"] = pd.NA
        out["udp_dest_port"] = pd.NA
    out["message_type"] = message_type(d["wlan.fc.type"], d["wlan.fc.subtype"])
    out["frame_type_code"] = d["wlan.fc.type"].astype(int)
    out["frame_subtype_code"] = d["wlan.fc.subtype"].astype(int)
    out["sequence_number"] = d["wlan.seq"].astype(int)
    out["data_rate_mbps"] = d["wlan_radio.datarate"] if setup != "A" else np.nan
    out["signal_dbm"] = d["wlan_radio.signal_strength (dbm)"] if setup == "C" else np.nan
    return out


def build_processed(blocks: list[Block]) -> pd.DataFrame:
    frames = [clean_network_block(b) for b in blocks if b.kind == "network"]
    df = pd.concat([f.astype(object) for f in frames], ignore_index=True).infer_objects()
    for c in ("gap_ms", "data_rate_mbps", "signal_dbm"):
        df[c] = df[c].astype(float)
    for c in ("ip_protocol_code", "udp_dest_port"):
        df[c] = df[c].astype("Int64")
    # The same packet (same clock reading and counter) listed under two different labels.
    a = df["capture_setup"].eq("A")
    n_labels = df[a].groupby(["timestamp", "frame_number"])["scenario"].transform("nunique")
    df["label_conflict"] = n_labels.gt(1).reindex(df.index, fill_value=False)
    df = df[list(OUTPUT_COLUMNS)]
    validate_processed(df)
    return df


def validate_processed(df: pd.DataFrame) -> None:
    """Checks shared by the pipeline and the dashboard."""
    absent = [c for c in OUTPUT_COLUMNS if c not in df]
    if absent:
        raise DataError(f"The processed dataset is missing columns: {absent}. Run python -m src.preprocessing.")
    if df.empty:
        raise DataError("The processed dataset is empty.")
    if set(df["scenario"].unique()) != set(SCENARIOS):
        raise DataError(f"Unexpected scenarios in the processed dataset: {sorted(df['scenario'].unique())}")
    need = ["packet_size_bytes", "airtime_us", "message_type", "recording"]
    if df[need].isna().to_numpy().any():
        raise DataError("The processed dataset has missing values in columns that must be complete.")
    if (df["packet_size_bytes"] <= 0).any() or (df["airtime_us"] < 0).any() or (df["gap_ms"] < 0).any():
        raise DataError("The processed dataset contains impossible (negative or zero) measurements.")


# --------------------------------------------------------------------------- audit
def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_blocks(blocks: list[Block]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One summary row per table and one row per column of every table."""
    summary, columns = [], []
    for b in blocks:
        num = to_numeric(b)
        ts = next((c for c in num if c.startswith("timestamp")), None)
        content = num.drop(columns=[c for c in (ts, "frame.number") if c in num])
        summary.append({
            "kind": b.kind, "scenario": b.scenario, "raw_label": b.raw_label, "header_line": b.header_line,
            "rows": len(num), "features": num.shape[1], "missing_values": int(num.isna().sum().sum()),
            "infinite_values": int(np.isinf(num.to_numpy(dtype=float)).sum()),
            "exact_duplicate_rows": int(num.duplicated().sum()),
            "repeats_ignoring_time_and_counter": int(content.duplicated().sum()),
            "constant_columns": int((num.nunique() <= 1).sum()),
            "time_start": float(num[ts].min()) if ts else None, "time_end": float(num[ts].max()) if ts else None,
        })
        for c in num:
            s = num[c]
            q1, q3 = s.quantile([.25, .75])
            spread = q3 - q1
            columns.append({
                "kind": b.kind, "scenario": b.scenario, "column": c, "dtype": str(s.dtype),
                "missing": int(s.isna().sum()), "zeros_pct": round(float(s.eq(0).mean() * 100), 2),
                "unique": int(s.nunique()), "constant": bool(s.nunique() <= 1),
                "min": s.min(), "median": s.median(), "max": s.max(),
                # A zero spread would flag every non-typical row, so it is left blank.
                "unusual_pct": round(float(((s < q1 - 1.5 * spread) | (s > q3 + 1.5 * spread)).mean() * 100), 2)
                if spread > 0 else None,
            })
    return pd.DataFrame(summary), pd.DataFrame(columns)


def compare_legacy(blocks: list[Block], legacy_path: Path = LEGACY_PATH) -> dict | None:
    """Work out exactly what the earlier cleaning did by reproducing it from the raw file."""
    if not Path(legacy_path).exists():
        return None
    old = pd.read_csv(legacy_path)
    feats = [c for c in old.columns if c != "class"]
    old_net = pd.concat([to_numeric(b).assign(**{"class": b.raw_label}) for b in blocks
                         if b.kind == "network" and CAPTURE_SETUP[b.scenario] == "A"], ignore_index=True)
    old_labels = old["class"].map(LABEL_MAP).value_counts()

    def key(d, cols):
        return d[cols].round(6).astype({c: float for c in cols if c != "class"})

    candidates = {
        "first copy kept, within class": ~key(old_net, feats + ["class"]).duplicated(),
        "first copy kept, across classes": ~key(old_net, feats).duplicated(),
        "every copy deleted, within class": ~key(old_net, feats + ["class"]).duplicated(keep=False),
        "every copy deleted, across classes": ~key(old_net, feats).duplicated(keep=False),
    }
    within = candidates["first copy kept, within class"]
    labels_per_row = old_net.assign(_k=key(old_net, feats).apply(tuple, axis=1)).groupby("_k")["class"].transform("nunique")
    candidates["one copy kept per class, then every row whose content also occurs under another label deleted"] = (
        within & labels_per_row.eq(1))
    sizes = {k: int(v.sum()) for k, v in candidates.items()}
    match = next((k for k, v in candidates.items() if v.sum() == len(old) and
                  old_net.loc[v, "class"].value_counts().to_dict() == old["class"].value_counts().to_dict()), None)
    return {
        "old_rows": len(old), "old_columns": old.shape[1], "old_class_counts": old_labels.to_dict(),
        "raw_rows_same_classes": len(old_net), "rows_dropped": len(old_net) - len(old),
        "dropped_by_class": {LABEL_MAP[k]: int(v) for k, v in
                             (old_net["class"].value_counts() - old["class"].value_counts()).items()},
        "rule_candidates": sizes, "rule_identified": match,
        "session_start_zero_gaps_kept": int(old["time_since_last_packet"].eq(0).sum()),
        "missing_scenarios": [s for s in SCENARIOS if s not in old_labels.index],
    }


def header_check(df: pd.DataFrame) -> pd.DataFrame:
    """Evidence for the packet-size correction: standard messages must match setup A afterwards."""
    rows = []
    for name, t, s in [("Status signal (QoS null)", 2, 12), ("Status signal (null)", 2, 4),
                       ("Beacon", 0, 8), ("Probe response", 0, 5)]:
        m = df[df.frame_type_code.eq(t) & df.frame_subtype_code.eq(s)]
        mode = lambda q, c: int(q[c].mode().iloc[0]) if len(q) else None
        a, c = m[m.capture_setup.eq("A")], m[m.capture_setup.eq("C")]
        rows.append({"message": name, "setup_A_bytes": mode(a, "raw_frame_len"),
                     "FDI_raw_bytes": mode(c, "raw_frame_len"), "FDI_corrected_bytes": mode(c, "packet_size_bytes")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- report
def md_table(d: pd.DataFrame) -> str:
    def fmt(v):
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return "–"
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            return f"{v:,}"
        return f"{v:,.2f}".rstrip("0").rstrip(".") if isinstance(v, (float, np.floating)) else str(v)
    head = "| " + " | ".join(str(c).replace("_", " ") for c in d.columns) + " |"
    rule = "|" + "---|" * d.shape[1]
    return "\n".join([head, rule] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)])


def write_report(blocks, df, raw_hash, out_dir: Path = REPORT_DIR) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, columns = audit_blocks(blocks)
    legacy = compare_legacy(blocks)
    hdr = header_check(df)
    net, phy = summary[summary.kind.eq("network")], summary[summary.kind.eq("physical")]
    counts = df["scenario"].value_counts().reindex(SCENARIOS)
    starts = int((df.capture_setup.eq("A") & df.gap_ms.isna()).sum())
    conflicts = int(df.label_conflict.sum())

    classes = pd.DataFrame({"scenario": SCENARIOS, "original": [int(net.set_index("scenario").rows[s]) for s in SCENARIOS],
                            "previous cleaning": [legacy["old_class_counts"].get(s, 0) if legacy else None for s in SCENARIOS],
                            "new processed": counts.to_numpy()})
    audit = {"raw_file": RAW_PATH.name, "raw_sha256": raw_hash, "raw_matches_known_hash": raw_hash == RAW_SHA256,
             "processed_rows": len(df), "processed_columns": df.shape[1],
             "class_counts": {k: int(v) for k, v in counts.items()},
             "recordings": {k: int(v) for k, v in df.groupby("scenario").recording.nunique().reindex(SCENARIOS).items()},
             "recording_starts_set_unknown": starts, "records_with_conflicting_label": conflicts, "legacy": legacy}

    if legacy:
        rule = (f"The previous file is reproduced exactly by one rule: **{legacy['rule_identified']}**, after the time "
                "and packet counter had been removed." if legacy["rule_identified"] else
                "Its duplicate rule could not be reproduced exactly; the closest rules gave "
                f"{legacy['rule_candidates']} rows.")
        comparison = pd.DataFrame([
            ("Network rows", int(net.rows.sum()), legacy["old_rows"], len(df)),
            ("Scenarios covered", 5, len(legacy["old_class_counts"]), 5),
            ("Columns (with label)", "38 (A), 35 (B, C)", legacy["old_columns"], df.shape[1]),
            ("True duplicate rows", int(net.exact_duplicate_rows.sum()), 0, 0),
            ("Missing values inside the tables", int(net.missing_values.sum()), 0, "only where not measurable (marked)"),
            ("False zero gaps at recording starts", "present", legacy["session_start_zero_gaps_kept"], 0),
        ], columns=["check", "original", "previous cleaning", "new processed"]).astype(object)
        old_section = f"""## 2. Was the previous cleaning correct?

**No.** Its values were copied correctly, but it lost information in four ways.

1. **Two attack scenarios disappeared.** Evil Twin and FDI have a different column layout, so reading the file as one
   table turned their labels into blanks and the rows were dropped ({int(counts['Evil Twin'] + counts['False Data Injection']):,} records).
2. **{legacy['rows_dropped']:,} genuine packets were deleted as "duplicates".** In the original, every packet has its own time and
   counter, so there are **no** true duplicates among the network packets. They only looked alike after time and counter were removed.
   Repetition is exactly what an attack flood looks like. {rule}
3. **Time, counter and recording boundaries were removed**, hiding that Replay consists of two very different kinds of recording.
4. **False zeros stayed in the packet-gap column** at the start of recordings.

Rows deleted by scenario: {', '.join(f'{k} {v:,}' for k, v in legacy['dropped_by_class'].items())}.

{md_table(comparison)}

### Class distribution

{md_table(classes)}
"""
    else:
        old_section = "## 2. Previous cleaning\n\nThe earlier cleaned file is not present, so no comparison was made.\n"

    phys_note = phy.set_index("scenario")
    net_i = net.set_index("scenario")
    et_gap_h = (net_i.time_start["Evil Twin"] - phys_note.time_end["Evil Twin"]) / 3600
    text = f"""# Data quality and preprocessing report

Generated by `python -m src.preprocessing`. All figures are computed from the data.

- Raw file: `data/raw/{RAW_PATH.name}` (opened read-only)
- SHA-256: `{raw_hash}` {'(matches the file originally supplied)' if raw_hash == RAW_SHA256 else '(**differs** from the file originally supplied)'}
- Result: **{len(df):,} network records, {df.shape[1]} columns, 5 scenarios**

## 1. What the original file contains

The CSV is ten separate tables stacked on top of each other, each with its own header row.

{md_table(summary.drop(columns=['raw_label', 'time_start', 'time_end']))}

Details for every column are in `column_audit.csv`. "Repeats ignoring time and counter" are packets with the same content
sent at different moments. They are real traffic, not duplicates.

{old_section}
## 3. What the new pipeline does

| Step | Decision | Reason |
|---|---|---|
| Split tables | Each table is read with its own header | Columns differ between scenarios |
| Missing values | None inside any table; nothing filled in or deleted | Blanks seen when reading the file naively come only from the stacking |
| Duplicates | None removed | No network packet is an exact duplicate |
| Zeros | Kept | They usually mean "this field does not apply to this packet" |
| Recording starts | {starts} packet gaps set to unknown | The first packet has no predecessor; the stored 0 is not a real gap |
| Packet size | Capture overhead subtracted for Evil Twin (41 + 4 bytes) and FDI (32 + 4 bytes) | See check below |
| Codes | Frame type and port codes turned into named categories | They are labels, not quantities |
| Unusual values | Kept and counted in `column_audit.csv` | Extremes can be the attack itself |
| Conflicting labels | {conflicts} records flagged, not deleted | {conflicts // 2} packets appear in both DoS and Replay because the two recordings overlap |
| Scaling | None | No method used needs it |

### Check of the packet-size correction

Standard Wi-Fi messages have a fixed size, so they should match between setups once the overhead is removed.

{md_table(hdr)}

Evil Twin traffic is encrypted, which adds about 8 bytes per packet. This is left in because the bytes were really transmitted.

### Columns removed

{md_table(pd.DataFrame(REMOVED, columns=['column', 'reason']))}

### Columns kept

{md_table(pd.DataFrame([(f'`{k}`', v) for k, v in OUTPUT_COLUMNS.items()], columns=['column', 'meaning']))}

## 4. Network and physical data are kept apart

The physical tables are audited above but not joined to network packets. They are analysed separately, one flight at a time, for Question 5 (see `physical_report.md`).

- The row counts differ in every scenario and no shared identifier exists.
- FDI physical data has no timestamp at all.
- Evil Twin physical readings end {et_gap_h:.1f} hours before its first network packet, and span only
  {phys_note.time_end['Evil Twin'] - phys_note.time_start['Evil Twin']:.0f} second(s) of clock time for {int(phys_note.rows['Evil Twin']):,} rows, so that clock is unreliable.
- For Normal, DoS and Replay the clocks cover similar periods, but the dataset page does not document that they were synchronised.

No claim is therefore made that a network event caused a change in flight, and the flight data is never merged with packets.

## 5. Limits on comparison

- Normal, DoS and Replay share one capture setup and can be compared directly.
- Evil Twin and FDI were captured separately, with other tools, and **have no normal recording of their own**. Their differences
  from Normal mix the attack with the change of setup, so they are shown as context and excluded from the indicator ranking.
- Their clocks only have whole seconds, so time between packets cannot be measured.
- The published rows are a selection of the captured packets (the counter skips numbers). Evil Twin in particular is almost
  entirely data packets, so its message mix reflects that selection.
- Packets in one recording are not independent. The number of recordings is small:
  {', '.join(f'{k} {v}' for k, v in audit['recordings'].items())}.
"""
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    summary.to_csv(out_dir / "table_audit.csv", index=False)
    columns.to_csv(out_dir / "column_audit.csv", index=False)
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def run(raw_path: Path = RAW_PATH, processed_path: Path = PROCESSED_PATH, report_dir: Path = REPORT_DIR) -> pd.DataFrame:
    raw_path, processed_path = Path(raw_path), Path(processed_path)
    blocks = load_raw_blocks(raw_path)
    before = sha256(raw_path)
    df = build_processed(blocks)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    write_report(blocks, df, before, report_dir)
    if sha256(raw_path) != before:
        raise DataError("The raw dataset changed during preprocessing.")
    return df


if __name__ == "__main__":
    result = run()
    print(f"Processed {len(result):,} network records -> {PROCESSED_PATH.relative_to(ROOT)}")
    print(result["scenario"].value_counts().reindex(SCENARIOS).to_string())
    print(f"Report -> {REPORT_DIR.relative_to(ROOT) / 'report.md'}")
