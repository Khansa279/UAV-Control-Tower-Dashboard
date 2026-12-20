# The Control Tower

*UAV Cyber-Physical Security Analysis: an interactive business intelligence approach to understanding cyberattack-related network behaviour and physical flight behaviour*

Data Visualizations Lab semester project, Department of Creative Technologies, Air University
Team **The Control Tower**: Khansa Aslam, Nayab Gul, Amna Batool

## Run it

**Windows:** double-click `run.bat`. It installs the required packages the first time and opens the dashboard in your browser.

**Any system** (Python 3.11 or newer), from this folder:

```
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at http://localhost:8501.

| Other commands | |
|---|---|
| `python -m src.preprocessing` | Rebuild the processed network dataset and the data-quality report |
| `python -m src.physical` | Rebuild the processed flight (physical) dataset and `physical_report.md` |
| `python -m pytest` | Run all checks (about one minute) |

## The business problem

Organisations that fly drones depend on wireless networks, and cyberattacks change how those networks behave. Technical network
data is hard to read. This dashboard summarises it so that operations and security managers can see what changes during an attack
and what is worth monitoring.

Questions 1 to 4 use the network data and Question 5 uses the physical flight data. The pages keep text short. Hover over a chart or its question mark for details. `Presentation_Guide.docx` explains every chart (`Presentation_Guide_Q5.md` covers Question 5),
the difference score and the limitations, with screenshots and speaking notes.

| Page | Business question |
|---|---|
| Executive Overview | What does the UAV network traffic landscape look like? |
| Network Behaviour Analysis | How does network behaviour change during cyberattacks? |
| Physical Flight Behaviour | How do physical UAV flight measurements differ across normal operations and simulated cyberattack scenarios? |
| Security Monitoring Indicators | Which network indicators are useful for security monitoring? |
| Business Insights & Recommendations | What should UAV management learn from the findings? |

## Main findings

- **Disconnect floods are easy to see.** Disconnect commands are 79% of De-auth DoS traffic and 0% of normal traffic. The typical
  gap between packets falls from 30.8 ms to 2.8 ms.
- **Replay has two patterns.** Four of the 12 Replay recordings contain a disconnect flood and look almost the same as DoS (2%
  difference). The other eight contain almost none, and their typical packet gap (28.9 ms) is close to normal.
- **Two indicators stand out every time.** Wi-Fi message type and airtime reservation were unusual in all 18 DoS and Replay
  recordings.
- **Replay moves the drone suddenly; DoS does not.** 8 of 10 Replay flights reached a higher speed than any of the 35 normal flights
  (up to 31, against 5), and 4 tilted more than any normal flight (up to 168°, against 11°). None of the 8 DoS flights went beyond
  the normal range. In the Replay flights that went beyond it, the fast readings came in one stretch late in the flight.
- **One indicator is not enough.** Quiet Replay has almost no disconnect commands, so monitoring them alone may be insufficient.
  Airtime reservation differs most there (162 µs, compared with 44 µs in normal traffic).

The text on the dashboard is generated from the data, so it changes if the data changes. The numbers above are a snapshot.

### Physical flight analysis (Question 5)

The raw file also holds a physical (flight) table for each scenario. They cannot be matched to network packets: the row counts differ,
there is no shared identifier, and the number of flights differs from the number of network recordings for DoS (8 against 6) and Replay
(10 against 12). The physical data is therefore analysed on its own, **one flight at a time**, and the dashboard never claims that an
attack caused a physical change.

| Chart | What it shows | Result |
|---|---|---|
| Highest speed in each flight | One dot per flight: the highest combined speed it reached | Replay: 8 of 10 flights above the normal maximum. DoS: 0 of 8 |
| Highest tilt in each flight | One dot per flight: the largest pitch or roll, in degrees (log scale) | Replay: 4 of 10 flights above the normal maximum. DoS: 0 of 8. One Evil Twin flight too (context only) |
| Flight timeline (animated) | Plays one flight's recorded speed readings in order, with a normal-maximum line. Pick Normal, De-auth DoS or Replay, a flight, and optionally a normal flight to compare | Replay flight 9: 4 of 90 readings above the normal maximum, from 45 s to the end. Normal flight 11: none of 104 |

**How to read them.** The white line is the highest value reached in any of the 35 normal flights. A dot to its right is a flight that
went beyond everything seen in normal flights. Because the same normal flights set the line, "0 of 35" for Normal is true by
construction, and the rule describes the data. It is not a tested attack detector.

**Flight timeline.** Each frame is one recorded reading, in recorded order, with no smoothing or estimation. Inside every flight the
readings are in strict time order, about 0.5 s apart, with no gap over 0.6 s (checked in `physical_report.md`). The x-axis is the
logging clock, because the drone's own flight timer differs from it by up to 7 s in some flights. Play, Pause and Replay control the
animation, and the slider shows how far through the flight it is. Readings above the highest speed of any normal flight are marked.
In all 8 Replay flights that went above it, those readings formed one stretch (4% to 21% of the flight's readings) that began 64% to 97%
of the way through. The data does not say why.

**Recommendation.** It sits on the Business Insights page with the other recommendations: watch flight speed and tilt alongside network
indicators. De-auth DoS shows clearly in the network data and not in flight; Replay shows in flight in most recordings.

**Not charted.** No flight path: there is no latitude/longitude, and mission-pad distances are only valid while the pad is
visible. Barometer, distance sensor and temperature depend on the site and day, not on flight behaviour.

## The data

Hassler, Mughal and Ismail (2023), *Cyber-Physical Dataset for UAVs Under Normal Operations and Cyber-Attacks*,
[doi:10.21227/6f22-py65](https://doi.org/10.21227/6f22-py65). Paper: [doi:10.1109/TITS.2023.3339728](https://doi.org/10.1109/TITS.2023.3339728).

The original CSV is ten separate tables stacked in one file: a network table and a physical table for each of five scenarios.
The dashboard uses all 42,258 network records.

| Scenario | Packets | Recordings | Captured with the normal flights? |
|---|---|---|---|
| Normal | 9,425 | 35 | Yes |
| De-auth DoS | 11,671 | 6 | Yes |
| Replay | 12,006 | 12 | Yes |
| Evil Twin | 5,683 | 5 | No, context only |
| False Data Injection | 3,473 | 2 | No, context only |

### What was wrong with the earlier cleaned file

- Evil Twin and False Data Injection were lost completely (9,156 records), because their tables have different columns.
- 1,033 genuine packets were deleted as duplicates. The original has no duplicate network packets.
- Time, packet counter and recording boundaries were removed, which hid the two kinds of Replay.
- The first packet of most recordings had a false gap of 0.

### What the new pipeline does

`src/preprocessing.py` splits the ten tables, checks every value, names the encoded categories, marks unknown gaps as unknown and
removes capture-tool overhead from Evil Twin and FDI packet sizes so that sizes are comparable. It deletes no network records and never
changes the raw file. Full details are in `results/preprocessing_report/report.md`.

## How the analysis works

**Difference score.** Put normal and attack packets into the same groups (for example, packet size ranges) and compare the
percentages. The score is the share of packets that would have to move to another group for the two patterns to match:
0% means identical, 100% means nothing in common. Example: if 30% of normal packets and 80% of attack packets are small, and
the rest are large, the score is 50%.

**Stood out.** A recording stands out if it differs from normal traffic more than the most unusual normal recording does.

**Priority.** High: average score of at least 50% *and* at least half of the attack recordings stand out. Moderate: one of the two.
Low: neither. It ranks what to watch, not how dangerous an attack is.

**Insights.** A finding is shown only if it is large enough: at least 10 percentage points, or at least 1.5 times faster or slower.

## Limitations

- The data comes from one experimental testbed with few attack recordings.
- Evil Twin and FDI have no normal flights from the same equipment, so their differences may come from the equipment. They are not ranked.
- Their clocks only record whole seconds, so packet gaps cannot be measured for them.
- The two Replay patterns ("Replay with Flood" and "Quiet Replay") are our names. The data does not explain their cause.
- The 28.9 ms gap of Quiet Replay pools all its packets. Single recordings range from 3.4 to 59.2 ms.
- Packets within one recording are not independent.
- The published file is a selection of the captured packets.
- 124 packets appear under both DoS and Replay. They are kept and flagged; removing them changes no score by more than 1 point.
- Ranking positions three to six are close and depend partly on the chosen ranges. The top two do not.
- Names such as "drone status updates" come from network ports (8889 and 8890, used by the Tello drone kit). This is our reading, not stated
  on the dataset page.
- Flight measurements are used only for Question 5, flight by flight. They cannot be matched reliably to individual packets.
- Only 35 normal, 8 DoS and 10 Replay flights. A flight starts when the drone's flight timer resets; the file has no flight number.
- The data does not say why Replay flights moved suddenly. They may include other manoeuvres than the normal flights.
- Evil Twin and FDI use another physical layout and equipment. Only their tilt is shown, as context, and it is not judged.
- Speed is in the dataset's own unit. Height and battery readings are processed and reported in `physical_report.md` but are not charted.
- The dashboard does not detect attacks. No detection model was built or tested.

## Project layout

```
app.py                     Entry point and navigation
views/                     The five dashboard pages
src/preprocessing.py       Raw data to processed data, plus the quality report
src/analysis.py            All network calculations
src/physical.py            Flight data: processing, flight summaries, checks, physical report
src/insights.py            Automatic findings and recommendations
src/visualizations.py      Charts and colours
src/ui.py                  Cards, tables, theme, cached data
assets/                    Sidebar logo
Presentation_Guide.docx    How to present the dashboard
tests/                     Checks against the raw file, and page tests
data/raw/                  Original dataset (never changed)
data/processed/            Dataset used by the dashboard
data/legacy/               Earlier cleaned file, kept only for the comparison in the report
results/                   Data-quality report and physical-data report
archive/                   The old eight-tab app, for reference (not used)
```
