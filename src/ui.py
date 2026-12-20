"""Shared Streamlit building blocks: theme, cached data access, cards and tables."""
from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from src import analysis as an
from src import physical as ph
from src.preprocessing import PROCESSED_PATH, DataError
from src.visualizations import ACCENT, BG, LINE, MUTED, PANEL, TEXT

CSS = f"""<style>
.block-container {{ padding: 2.4rem 2.4rem 2.5rem; max-width: 1440px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
[data-testid="stSidebarNavLink"] {{ padding: 9px 12px; border-radius: 8px; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: #17395A; }}
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {{ color: {ACCENT}; }}
[class*="st-key-card"] {{ background: {PANEL}; border-color: transparent !important; border-radius: 12px; }}
.ptitle {{ color: {TEXT}; font-size: 1.95rem; font-weight: 700; line-height: 1.2; margin: 0; }}
.pq {{ color: {MUTED}; font-size: 1.08rem; margin: 4px 0 8px; }}
.sect {{ color: {TEXT}; font-size: 1.3rem; font-weight: 650; margin: 14px 0 10px; }}
/* Streamlit pulls the next element up by 1rem, so blocks that end a section push back. */
.grid, .tw, .pr, .take, .notice {{ margin-bottom: 1rem !important; }}
.grid {{ display: grid; gap: 16px; }}
.g4 {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
.g3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
.g5 {{ grid-template-columns: repeat(5, minmax(0, 1fr)); }}
@media (max-width: 1100px) {{ .g3, .g4, .g5 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@media (max-width: 560px) {{ .g3, .g4, .g5 {{ grid-template-columns: 1fr; }} .block-container {{ padding: 3rem 1rem 2rem; }} }}
.c {{ background: {PANEL}; border-radius: 12px; padding: 16px 18px; color: {TEXT}; line-height: 1.45; }}
.kl {{ color: {MUTED}; font-size: 1rem; display: flex; align-items: center; gap: 8px; }}
.kv {{ font-size: 2.15rem; font-weight: 700; line-height: 1.25; font-variant-numeric: tabular-nums; }}
.ks {{ color: {MUTED}; font-size: .98rem; }}
.dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex: none; }}
.ih .dot, .tw .dot {{ margin-right: 5px; }}
.lg {{ display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: .95rem; color: {TEXT}; margin-bottom: 1rem; }}
.lg span {{ display: inline-flex; align-items: center; gap: 7px; }}
.lg i {{ width: 12px; height: 12px; border-radius: 3px; }}
.lg i.mark {{ width: 3px; height: 16px; border-radius: 0; }}
.ih {{ font-weight: 650; font-size: 1.06rem; line-height: 1.3; margin-bottom: 4px; }}
.ct {{ font-weight: 650; font-size: 1.14rem; color: {TEXT}; }}
.cs {{ color: {MUTED}; font-size: .98rem; margin: 0 0 1rem; line-height: 1.4; }}
.cf {{ background: {BG}; border-radius: 8px; padding: 10px 14px; margin: 0 0 16px; font-size: 1.02rem; line-height: 1.45; }}
.notice {{ background: #2E2914; border-radius: 10px; padding: 10px 16px; line-height: 1.45; }}
.tw {{ overflow-x: auto; }}
.tw table {{ width: 100%; border-collapse: collapse; margin: 0; }}
.tw th {{ text-align: left; color: {MUTED}; font-weight: 600; padding: 8px 10px; border: 0; border-bottom: 1px solid {LINE}; }}
.tw td {{ padding: 12px 10px; border: 0; border-bottom: 1px solid {LINE}; vertical-align: middle; }}
.tw tr:last-child td {{ border-bottom: 0; }}
.big {{ font-size: 1.5rem; font-weight: 700; line-height: 1.2; white-space: nowrap; }}
.same, .diff {{ display: inline-block; border-radius: 10px; padding: 1px 10px; font-size: .95rem; margin-top: 4px; }}
.same {{ background: #17443F; color: #C9F2E4; }}
.diff {{ background: #5C4513; color: #FFEBC2; }}
.pr {{ display: grid; grid-template-columns: 130px 1fr; gap: 12px 18px; align-items: start; }}
.pr .chips {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
.chip {{ border-radius: 10px; padding: 10px 14px; }}
.chip.High {{ background: #176469; }} .chip.Moderate {{ background: #1B3653; }} .chip.Low {{ background: {BG}; }}
.chip b {{ display: block; line-height: 1.3; }}
.lvl {{ font-weight: 650; font-size: 1.08rem; padding-top: 10px; }}
@media (max-width: 900px) {{ .pr {{ grid-template-columns: 1fr; }} .pr .chips {{ grid-template-columns: 1fr 1fr; }} }}
.take {{ background: #176469; color: #FFFFFF; border-radius: 12px; padding: 20px 24px; font-size: 1.3rem; font-weight: 650; line-height: 1.4; margin-top: 8px; }}
</style>"""

CONTEXT_NOTE = "* Different equipment and no normal baseline of its own. Context only."


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


# --------------------------------------------------------------------------- cached data
@st.cache_data(show_spinner="Loading UAV network data…")
def _load(mtime: float) -> pd.DataFrame:
    return an.add_behaviour_group(an.load_processed())


def data() -> pd.DataFrame:
    """Processed data, or a readable message and a stopped page."""
    try:
        if not PROCESSED_PATH.exists():
            from src.preprocessing import run
            with st.spinner("Preparing the dataset for first use…"):
                run()
        return _load(PROCESSED_PATH.stat().st_mtime)
    except DataError as e:
        st.error(f"**The dashboard cannot show results.** {e}", icon=":material/error:")
    except OSError as e:
        st.error(f"**The data files could not be read or written.** {e}", icon=":material/error:")
    st.stop()


@st.cache_data(show_spinner="Loading UAV flight data…")
def _load_flights(mtime: float) -> pd.DataFrame:
    return ph.flight_summary(ph.load_physical())


@st.cache_data(show_spinner="Loading UAV flight data…")
def _load_readings(mtime: float) -> pd.DataFrame:
    return ph.load_physical()


def physical() -> pd.DataFrame:
    """Every recorded physical reading (flights() holds one row per flight)."""
    flights()  # creates the file on first use and shows any error
    return _load_readings(ph.PHYSICAL_PATH.stat().st_mtime)


def flights() -> pd.DataFrame:
    """One row per flight (physical data), or a readable message and a stopped page."""
    data()  # the physical report compares with the network data, so that must exist first
    try:
        if not ph.PHYSICAL_PATH.exists():
            with st.spinner("Preparing the flight data for first use…"):
                ph.run()
        return _load_flights(ph.PHYSICAL_PATH.stat().st_mtime)
    except DataError as e:
        st.error(f"**The dashboard cannot show results.** {e}", icon=":material/error:")
    except OSError as e:
        st.error(f"**The data files could not be read or written.** {e}", icon=":material/error:")
    st.stop()


@st.cache_data(show_spinner="Comparing recordings…")
def _rank(mtime: float, _df: pd.DataFrame) -> pd.DataFrame:
    return an.rank_indicators(_df)


def ranking_table(df: pd.DataFrame) -> pd.DataFrame:
    return _rank(PROCESSED_PATH.stat().st_mtime, df)


# --------------------------------------------------------------------------- components
def choose(label: str, options: list[str], default: str, key: str, help: str | None = None) -> str:
    """Button-style selector where one option is always active."""
    return st.segmented_control(label, options, default=default, key=key, help=help, required=True)


def page_header(title: str, question: str) -> None:
    html(f'<div class="ptitle" role="heading" aria-level="1">{escape(title)}</div><p class="pq">{escape(question)}</p>')


def section(title: str) -> None:
    html(f'<div class="sect" role="heading" aria-level="2">{escape(title)}</div>')


def dot(color: str) -> str:
    return f'<span class="dot" style="background:{color}"></span>'


def kpis(items: list[tuple]) -> None:
    """items: (label, value, note, colour or None)"""
    html('<div class="grid g4">' + "".join(
        f'<div class="c"><div class="kl">{dot(c) if c else ""}{escape(label)}</div><div class="kv">{escape(value)}</div>'
        f'<div class="ks">{escape(note)}</div></div>' for label, value, note, c in items) + "</div>")


def card(key: str, title: str, tip: str, finding: str, subtitle: str = ""):
    """Frame shared by every chart: title with a help tooltip, the content, one finding.

    Use as a context manager; the finding is added when the block ends.
    """
    return _Card(key, title, tip, finding, subtitle)


class _Card:
    def __init__(self, key, title, tip, finding, subtitle):
        self.args = (title, tip, finding, subtitle)
        self.box = st.container(border=True, key=f"card_{key}", height="stretch")

    def __enter__(self):
        self.box.__enter__()
        title, tip, _, subtitle = self.args
        st.markdown(f'<span class="ct">{escape(title)}</span>', unsafe_allow_html=True, help=tip)
        if subtitle:
            html(f'<p class="cs">{escape(subtitle)}</p>')

    def __exit__(self, *exc):
        if exc[0] is None and self.args[2]:
            html(f'<p class="cf">{escape(self.args[2])}</p>')
        return self.box.__exit__(*exc)


def chart(key: str, fig) -> None:
    """Nothing is drawn without a figure: the card's finding then says why."""
    if fig is not None:
        st.plotly_chart(fig, width="stretch", theme=None, key=f"fig_{key}", config={"displayModeBar": False})


def legend(items: list[tuple[str, str]], marker: str = "") -> None:
    """Coloured squares with names; the item called `marker` is drawn as a thin line."""
    html('<div class="lg">' + "".join(
        f'<span><i{" class=mark" if name == marker else ""} style="background:{color}"></i>{escape(name)}</span>'
        for name, color in items) + "</div>")


def chart_card(key: str, title: str, tip: str, fig, finding: str, subtitle: str = "", keys: list[tuple[str, str]] | None = None,
               marker: str = "") -> None:
    """keys: legend entries (name, colour)."""
    with card(key, title, tip, finding, subtitle):
        if keys and fig is not None:
            legend(keys, marker)
        chart(key, fig)


def comparison_table(rows: list[tuple]) -> None:
    """rows: (group, colour, [(value, is_similar or None for the reference row, label), ...])"""
    cells = "".join(
        f"<tr><td><b>{dot(color)} {escape(name)}</b></td>" + "".join(
            f'<td><div class="big">{escape(v)}</div>'
            + (f'<span class="ks">{escape(label)}</span>' if same is None else
               f'<span class="{"same" if same else "diff"}">{escape(label)}</span>') + "</td>"
            for v, same, label in values) + "</tr>" for name, color, values in rows)
    html('<div class="tw"><table><thead><tr><th>Traffic</th><th>Time between packets</th><th>Airtime reservation</th></tr></thead>'
         f"<tbody>{cells}</tbody></table></div>")


def priority_summary(rank: pd.DataFrame) -> None:
    out = ""
    for level in ("High", "Moderate", "Low"):
        d = rank[rank.priority.eq(level)]
        if len(d):
            out += f'<div class="lvl">{level}</div><div class="chips">' + "".join(
                f'<div class="chip {level}"><b>{escape(r.label)}</b>{r.score:.0f}% difference<br>'
                f"Unusual in {r.stands_out} of {r.recordings}</div>" for r in d.itertuples()) + "</div>"
    html(f'<div class="pr">{out}</div>')


def text_cards(items: list[tuple[str, str]], columns: int, colors: list[str] | None = None) -> None:
    html(f'<div class="grid g{columns}">' + "".join(
        f'<div class="c"><div class="ih">{dot(colors[i]) + " " if colors else ""}{escape(t)}</div>'
        f'<div class="ks">{escape(s)}</div></div>' for i, (t, s) in enumerate(items)) + "</div>")


def notice(text: str) -> None:
    html(f'<div class="notice">{escape(text)}</div>')


def takeaway(text: str) -> None:
    html(f'<div class="take">{escape(text)}</div>')

