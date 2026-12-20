# The Control Tower

*A UAV network security dashboard: an interactive business intelligence approach to understanding cyberattack-related network behaviour*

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
| `python -m src.preprocessing` | Rebuild the processed dataset and the data-quality report |
| `python -m pytest` | Run all checks (about one minute) |

## The business problem

Organisations that fly drones depend on wireless networks, and cyberattacks change how those networks behave. Technical network
data is hard to read. This dashboard summarises it so that operations and security managers can see what changes during an attack
and what is worth monitoring.

The pages keep text short. Hover over a chart or its question mark for details. `Presentation_Guide.docx` explains every chart,
the difference score and the limitations, with screenshots and speaking notes.

| Page | Business question |
|---|---|
| Executive Overview | What does the UAV network traffic landscape look like? |
| Network Behaviour Analysis | How does network behaviour change during cyberattacks? |
| Security Monitoring Indicators | Which network indicators are useful for security monitoring? |
| Business Insights & Recommendations | What should UAV management learn from the findings? |

## Main findings

- **Disconnect floods are easy to see.** Disconnect commands are 79% of De-auth DoS traffic and 0% of normal traffic. The typical
  gap between packets falls from 30.8 ms to 2.8 ms.
- **Replay has two patterns.** Four of the 12 Replay recordings contain a disconnect flood and look almost the same as DoS (2%
  difference). The other eight contain almost none, and their typical packet gap (28.9 ms) is close to normal.
- **Two indicators stand out every time.** Wi-Fi message type and airtime reservation were unusual in all 18 DoS and Replay
  recordings.
- **One indicator is not enough.** Quiet Replay has almost no disconnect commands, so monitoring them alone may be insufficient.
  Airtime reservation differs most there (162 µs, compared with 44 µs in normal traffic).

The text on the dashboard is generated from the data, so it changes if the data changes. The numbers above are a snapshot.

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
- Flight measurements are audited but not used, because they cannot be matched reliably to individual packets.
- The dashboard does not detect attacks. No detection model was built or tested.

## Project layout

```
app.py                     Entry point and navigation
views/                     The four dashboard pages
src/preprocessing.py       Raw data to processed data, plus the quality report
src/analysis.py            All calculations
src/insights.py            Automatic findings and recommendations
src/visualizations.py      Charts and colours
src/ui.py                  Cards, tables, theme, cached data
assets/                    Sidebar logo
Presentation_Guide.docx    How to present the dashboard
tests/                     Checks against the raw file, and page tests
data/raw/                  Original dataset (never changed)
data/processed/            Dataset used by the dashboard
data/legacy/               Earlier cleaned file, kept only for the comparison in the report
results/                   Data-quality and preprocessing report
archive/                   The old eight-tab app, for reference (not used)
```
