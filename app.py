"""The Control Tower: entry point. Start with:  streamlit run app.py"""
import streamlit as st

from src import ui

st.set_page_config(page_title="The Control Tower", page_icon=":material/cell_tower:",
                   layout="wide", initial_sidebar_state="auto")
ui.html(ui.CSS)

page = st.navigation([
    st.Page("views/overview.py", title="Executive Overview", icon=":material/dashboard:", default=True),
    st.Page("views/network_analysis.py", title="Network Behaviour", icon=":material/lan:"),
    st.Page("views/physical_behaviour.py", title="Physical Behaviour", icon=":material/flight:"),
    st.Page("views/monitoring_indicators.py", title="Monitoring Indicators", icon=":material/monitoring:"),
    st.Page("views/business_insights.py", title="Business Insights", icon=":material/lightbulb:"),
])
st.logo("assets/logo.svg", size="large")
page.run()
