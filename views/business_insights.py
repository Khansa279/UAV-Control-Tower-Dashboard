"""Question 4: What should UAV management learn from these findings?"""
import streamlit as st

from src import analysis as an
from src import insights, ui
from src import visualizations as viz

df = ui.data()
rank = ui.ranking_table(df)
ui.page_header("Business Insights & Recommendations", "What should UAV management learn from these findings?")

ui.section("What we discovered")
left, right = st.columns([1.15, 1])
with left:
    ui.chart_card("recordings", "Only some Replay attacks look like DoS",
                  f"The 12 Replay recordings fall into two groups. Replay with Flood: at least {an.FLOOD_THRESHOLD:.0f}% of the "
                  "recording's packets are disconnect commands. Quiet Replay: less than that.",
                  viz.disconnect_bars(an.disconnect_summary(df)), insights.recordings_finding(df),
                  "Out of every 100 packets, how many are disconnect commands?")
with right:
    with ui.card("quiet", "Quiet Replay: normal timing, unusual airtime",
                 "Typical (median) values of all packets in each group. Airtime reservation is how long a packet asks to keep the radio channel.",
                 insights.quiet_finding(df), "Typical values compared with normal traffic."):
        groups = an.comparison_matrix(df, [an.NORMAL, an.REPLAY_QUIET, an.REPLAY_FLOOD])
        base = groups.loc[an.NORMAL]
        rows = []
        for name, r in groups.iterrows():
            ref = name == an.NORMAL
            gap, air = (insights.versus_normal(r[c], base[c]) for c in ("median_gap_ms", "median_airtime_us"))
            rows.append((name, viz.COLORS[name], [
                (insights.ms(r.median_gap_ms), None if ref else gap[0], "Baseline" if ref else gap[1]),
                (f"{r.median_airtime_us:.0f} µs", None if ref else air[0], "Baseline" if ref else air[1])]))
        ui.comparison_table(rows)

ui.section("What to watch")
with ui.card("priorities", "Recommended monitoring priorities",
             "Each tile shows the average difference score and in how many of the 18 DoS and Replay recordings the indicator was unusual. High: average difference score of at least 50% and unusual in at least half of them. "
             "Moderate: one of the two. Low: neither.",
             "High means watch first, not more dangerous. The thresholds are ours, not certified risk ratings."):
    ui.priority_summary(rank)

ui.section("What management should consider")
ui.text_cards(insights.recommendations(df), 5)
ui.takeaway(insights.TAKEAWAY)
