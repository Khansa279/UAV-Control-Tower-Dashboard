"""Question 2: How does network behaviour change during cyberattacks?"""
import streamlit as st

from src import analysis as an
from src import insights, ui
from src import visualizations as viz

df = ui.data()
ui.page_header("Network Behaviour Analysis", "How does network behaviour change during cyberattacks?")

scenario = ui.choose("Compare normal traffic with", an.ATTACKS, "De-auth DoS", "scenario")
if scenario in an.CONTEXT:
    ui.notice(f"{scenario} used different equipment and has no normal baseline of its own. Differences may not be caused by the attack.")

n = an.key_measures(df[df.scenario.eq(an.NORMAL)])
a = an.key_measures(df[df.scenario.eq(scenario)])
color = viz.COLORS[scenario]
ui.kpis([
    ("Disconnect commands", insights.pct(a["disconnect_pct"]), f"Normal: {insights.pct(n['disconnect_pct'])}", color),
    ("Data transfer messages", insights.pct(a["data_pct"]), f"Normal: {insights.pct(n['data_pct'])}", color),
    ("Packets up to 40 bytes", insights.pct(a["small_pct"]), f"Normal: {insights.pct(n['small_pct'])}", color),
    ("Typical packet gap", insights.ms(a["median_gap_ms"]) if a["median_gap_ms"] else "n/a",
     f"Normal: {insights.ms(n['median_gap_ms'])}", color),
])


def compare(key: str, title: str) -> None:
    t = an.mix_table(df, an.BY_KEY[key], [an.NORMAL, scenario])
    fig = viz.normal_vs(t, scenario) if t.group.nunique() == 2 else None
    ui.chart_card(key, title, an.BY_KEY[key].why, fig, insights.mix_finding(df, key, scenario),
                  keys=[(an.NORMAL, viz.COLORS[an.NORMAL]), (scenario, color)])


left, right = st.columns(2)
with left:
    compare("message", "Wi-Fi message types")
with right:
    compare("size", "Packet size")

left, right = st.columns(2)
with left:
    fig = viz.gap_boxes(an.spread(df, "gap_ms", [an.NORMAL, scenario])) if scenario in an.DIRECT else None
    ui.chart_card("gap", "Time between packets",
                  "The line inside each box is the typical (median) gap. The box holds the middle half of packets, the thin "
                  "lines the 5th to 95th percentile. Further left is faster.", fig, insights.gap_finding(df, scenario))
with right:
    compare("purpose", "Traffic purpose")

ui.section("One indicator across all scenarios")
keys = [i.key for i in an.INDICATORS]
key = st.selectbox("Network indicator", keys, index=keys.index("airtime"), format_func=lambda k: an.BY_KEY[k].label, key="explore", width=380)
ind = an.BY_KEY[key]
ui.chart_card("explore_grid", ind.label, ind.why + " Each row adds up to 100%. Brighter means a larger share.",
              viz.mix_grid(an.mix_table(df, ind, an.SCENARIOS), ind), insights.mix_finding(df, key, "De-auth DoS"),
              ui.CONTEXT_NOTE if ind.all_setups else "Not measured for Evil Twin and False Data Injection.")
