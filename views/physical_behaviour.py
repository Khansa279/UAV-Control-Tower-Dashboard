"""Question 5: How do physical UAV flight measurements differ across normal operations and simulated cyberattack scenarios?"""
import streamlit as st

from src import insights, ui
from src import physical as ph
from src import visualizations as viz

df_flights = ui.physical()
fs = ui.flights()
mv, lim = ph.sudden_movement(fs).set_index("scenario"), ph.normal_limits(fs)
limit = lim["peak_speed"]
ui.page_header("Physical Flight Behaviour",
               "How do physical UAV flight measurements differ across normal operations and simulated cyberattack scenarios?")

ui.kpis([
    ("Flights compared", str(int(mv.loc[ph.DIRECT, "flights"].sum())),
     ", ".join(f"{mv.loc[s, 'flights']} {s}" for s in ph.DIRECT), None),
    *[(f"{s} flights", f"{mv.loc[s, 'either']} of {mv.loc[s, 'flights']}",
       "set the normal range" if s == ph.NORMAL else "with sudden speed or tilt", viz.COLORS[s]) for s in ph.DIRECT],
])

KEYS = [("Highest in any normal flight", viz.TEXT)]
MARK = KEYS[0][0]

left, right = st.columns(2)
with left:
    ui.chart_card("speed", "Highest speed in each flight",
                  "Each dot is one flight: the highest combined speed (forward, sideways and up or down) it reached, in the dataset's "
                  "own unit. The white line is the highest value in any normal flight.",
                  viz.flight_dots(fs, "peak_speed", ph.DIRECT, lim["peak_speed"], xtitle="Highest speed in the flight", xrange=[0, 34], rows=len(ph.SCENARIOS)),
                  insights.speed_finding(fs), "Each dot is one flight.", KEYS, MARK)
with right:
    ui.chart_card("tilt", "Highest tilt in each flight",
                  "Each dot is one flight: the largest forward-back or sideways tilt it reached, in degrees. Log scale: equal steps "
                  f"to the right are equal multiples. The white line is the highest value in any normal flight. {ui.CONTEXT_NOTE}",
                  viz.flight_dots(fs, "peak_tilt", ph.SCENARIOS, lim["peak_tilt"], "°", "Highest tilt in the flight (degrees, log scale)",
                                  log=True, ticks=[1, 2, 5, 10, 20, 50, 100, 180]),
                  insights.tilt_finding(fs), "Each dot is one flight.", KEYS, MARK)

ui.section("Flight timeline")


def flight_label(scenario: str):
    peak = fs[fs.scenario.eq(scenario)].set_index("flight").peak_speed
    return (lambda f: f"Flight {f} · top speed {peak[f]:.0f}"), int(peak.idxmax()), [int(f) for f in peak.index]


c1, c2, c3, c4 = st.columns([1.35, 1, 1, 1])
with c1:
    scenario = ui.choose("Flight to watch", ph.DIRECT, "Replay", "tl_scenario")
fmt, best, options = flight_label(scenario)
with c2:
    flight = st.selectbox("Flight", options, index=options.index(best), format_func=fmt, key=f"tl_flight_{scenario}")
compare = False
if scenario != ph.NORMAL:
    with c3:
        compare = st.toggle("Compare with a normal flight", value=True, key="tl_compare")
    if compare:
        nfmt, nbest, noptions = flight_label(ph.NORMAL)
        with c4:
            normal_flight = st.selectbox("Normal flight", noptions, index=noptions.index(nbest), format_func=nfmt, key="tl_normal_flight")

panels = [dict(label=f"{scenario} · flight {flight}", color=viz.COLORS[scenario],
               r=ph.flight_readings(df_flights, scenario, flight, limit))]
if compare:
    panels.insert(0, dict(label=f"Normal · flight {normal_flight}", color=viz.COLORS[ph.NORMAL],
                          r=ph.flight_readings(df_flights, ph.NORMAL, normal_flight, limit)))
TL_KEYS = [("Highest speed in any normal flight", viz.TEXT), ("Reading above it", viz.ALERT)]
ui.chart_card(f"timeline_{scenario.replace(' ', '_')}_{flight}_{compare}_{normal_flight if compare else 0}", "Speed during the flight",
              "Press Play to watch the recorded readings of the flight one after another (about two per second of flight time). "
              "The marker is the current reading, and the slider shows how far through the flight it is. "
              "The white line is the highest speed in any normal flight. Readings above it are marked.",
              viz.flight_timeline(panels, limit),
              " ".join(insights.timeline_finding(p["r"], *p["label"].split(" · flight "), limit) for p in panels[::-1]),
              "Every point is a recorded reading. Both flights play at the same pace.", TL_KEYS, TL_KEYS[0][0])

ui.section("What we found")
ui.text_cards(insights.physical_cards(fs, ph.bursts(df_flights, limit)), 4,
              [viz.COLORS["De-auth DoS"], viz.COLORS["Replay"], viz.ACCENT, viz.COLORS["Evil Twin"]])
