"""Question 1: What does the UAV network traffic landscape look like?"""
import streamlit as st

from src import analysis as an
from src import insights, ui
from src import visualizations as viz

df = ui.data()
k, counts = an.overview_kpis(df), an.scenario_counts(df)

ui.page_header("Executive Overview", "What does the UAV network traffic landscape look like?")
ui.kpis([
    ("Total packets", f"{k['total']:,}", f"from {k['recordings']} recordings", None),
    ("Normal packets", f"{k['normal']:,}", f"{k['normal_pct']:.1f}% of the dataset", viz.COLORS[an.NORMAL]),
    ("Attack packets", f"{k['attack']:,}", f"{k['attack_pct']:.1f}% of the dataset", viz.COLORS["De-auth DoS"]),
    ("Attack types", str(k["attack_categories"]), "simulated in an experiment", None),
])

left, right = st.columns([1, 1.5])
with left:
    ui.chart_card("donut", "Normal vs attack traffic", "Share of all packets in the dataset.", viz.donut(k),
                  "This is the mix of the experiment, not how often real UAVs are attacked.")
with right:
    ui.chart_card("scenarios", "Packets by scenario", "Hover over a bar to see its share and number of recordings.",
                  viz.scenario_bars(counts), insights.scenario_finding(counts))

ui.section("The four attacks")
ATTACKS = [
    ("De-auth DoS", "Fake disconnect commands cut the drone's link."),
    ("Replay", "Genuine messages are recorded and sent again."),
    ("Evil Twin", "A fake network imitates the real one."),
    ("False Data Injection", "False information is sent to mislead."),
]
ui.text_cards(ATTACKS, 4, [viz.COLORS[name] for name, _ in ATTACKS])
