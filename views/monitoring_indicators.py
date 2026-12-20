"""Question 3: Which network indicators are useful for security monitoring?"""
import streamlit as st

from src import analysis as an
from src import insights, ui
from src import visualizations as viz

df = ui.data()
rank = ui.ranking_table(df)
ui.page_header("Security Monitoring Indicators", "Which network indicators are useful for security monitoring?")

BOTH = "Both attacks"
choice = ui.choose("Rank indicators for", [BOTH, *an.DIRECT], BOTH, "rank_for",
                   help="Only De-auth DoS and Replay share their equipment with normal traffic, so only they can be ranked fairly.")
by = "score" if choice == BOTH else choice
HEIGHT = 380

left, right = st.columns([1, 1.12])
with left:
    ui.chart_card("rank", "Top five monitoring indicators",
                  "0% means the attack looks the same as normal traffic. 100% means nothing in common. The white mark is the largest "
                  "difference found between normal recordings, so a bar well past it is more than everyday variation.",
                  viz.ranking(rank.sort_values(by, ascending=False).head(5), by, HEIGHT), insights.ranking_finding(rank),
                  "A higher score means the attack's traffic pattern differs more from normal traffic.",
                  [("Attack vs normal", viz.ACCENT), ("Largest difference between normal recordings", viz.TEXT)],
                  marker="Largest difference between normal recordings")
with right:
    split = insights.replay_split(df)
    m = an.score_matrix(df, ["De-auth DoS", an.REPLAY_FLOOD, an.REPLAY_QUIET, *an.CONTEXT]).loc[rank.key]
    ui.chart_card("matrix", "Difference from normal by attack",
                  f"Same difference score, shown for each attack. {ui.CONTEXT_NOTE} n/a: not measured.",
                  viz.score_grid(m, HEIGHT + viz.LEGEND_HEIGHT), insights.matrix_finding(m),
                  f"Replay with Flood: {split['flood']} recordings full of disconnect commands. Quiet Replay: {split['quiet']} with almost none.")

st.caption(ui.CONTEXT_NOTE.replace("*", r"\*", 1) + " A high score shows a difference. It is not proof of attack detection.")
