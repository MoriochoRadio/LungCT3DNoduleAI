<img src="docs/readme/banner_en.png" width="100%" alt="LungCT3DNoduleAI — chest CT lung nodule detection and 3D view on the web. A 2025-1 Convergence Design project where I led a team of 6 as PM for 15 weeks. Excellence Award at the design-course showcase, 100% complete in MS Project, continued as L-POT up to liver CT">

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![MS Project](https://img.shields.io/badge/MS_Project-217346) ![Award](https://img.shields.io/badge/Design--Course_Showcase-Excellence_Award_(2025--1)-1A5FB4)

[한국어](README.md) | **English**

</div>

> [!IMPORTANT]
> An undergraduate design-course team project for academic purposes. It is not a medical device and does not replace clinical reading. This repository keeps the code as it was at the June 2025 presentation.

## At a glance

<table>
<tr><th width="130" align="left">Intent</th><td>Let AI find whether and where a nodule is in a CT, so patients can look at their CT in 2D and 3D for reference</td></tr>
<tr><th align="left">Period · Team</th><td>Mar – Jun 2025 (15 weeks) · team of 6 · Konyang University, Dept. of Medical IT Engineering, Convergence Design and Project I</td></tr>
<tr><th align="left">Stack</th><td>Python · PyTorch · pydicom · trimesh · scikit-image · Streamlit · MS Project</td></tr>
<tr><th align="left">My role</th><td><b>PM — schedule · owners · due dates (MS Project) · 4 PM documents · CT data collection · took part in preprocessing</b></td></tr>
<tr><th align="left">Key results</th><td>Finished the 15-week schedule at <b>100% complete in MS Project</b> before the final presentation<br>Design-Course Showcase, <b>Excellence Award</b> (2025-1)<br>Continued as <a href="https://github.com/MoriochoRadio/AILungandLiver">L-POT</a> in semester 2, extended <b>to liver CT</b></td></tr>
</table>

<p align="center">
<a href="#1-why-we-built-it">Why we built it</a> ·
<a href="#2-what-it-does">What it does</a> ·
<a href="#3-how-we-built-it">How we built it</a> ·
<a href="#4-results-and-limits">Results and limits</a> ·
<a href="#5-review">Review</a> ·
<a href="#code-and-running-it">Code and running it</a>
</p>

## 1. Why we built it

Lung cancer is the leading cause of cancer death in Korea, and the later it is found, the fewer chances there are to act. Yet patients who have had a CT scan can hardly know their own condition until the reading comes out.

| Problem | Today | This project |
|---|---|---|
| **Early&nbsp;detection** | Finding a nodule late means losing the chance to act | AI predicts whether and where a nodule is, as reference information |
| **Waiting&nbsp;for&nbsp;reading** | Patients cannot look at their own CT and can only wait | Upload a CT to see it in 3D with suspected nodules marked |
| **Tools&nbsp;for&nbsp;patients** | Lung CT analysis systems are only for clinicians | A web page for patients, for reference and not diagnosis |

## 2. What it does

Zip the CT files (DICOM) and upload them to see the nodule probability, the 3D shape and the CT slices on one screen.

<img src="docs/readme/flow_en.png" width="100%" alt="Three web screens. 1 After uploading a CT zip: no-nodule probability 15.4%, nodule probability 84.6%, prediction nodule present. 2 The 3D viewer shows the lung as gray points and the suspected nodule as red points. 3 The slice viewer scrolls through CT slices one by one with a slider">

| User | What they can do |
|---|---|
| **Patient** | Upload a CT received from the hospital and look at suspected nodules before the next visit (diagnosis stays with clinicians) |

## 3. How we built it

We collected public lung CTs, turned them into 3D shapes, trained AI to find nodule areas on them, and attached it to a web page. As PM I owned the schedule for this whole flow and took part in the first two steps.

```mermaid
flowchart LR
    D[Public lung CT collection<br/>TCIA · LIDC-IDRI] --> P[Preprocessing<br/>DICOM → lung area<br/>→ 3D shape]
    P --> M[AI model design · training<br/>nodule area prediction]
    M --> W[Streamlit web<br/>probability · 3D · slices]
    PM[PM<br/>schedule · owners · due dates<br/>4 PM documents] -.-> D & P & M & W
    classDef mine fill:#FFFFFF,stroke:#C8322B,stroke-width:3px,color:#C8322B
    classDef shared fill:#FFFFFF,stroke:#C8322B,stroke-width:2px,stroke-dasharray:5 3,color:#2B3038
    classDef plain fill:#FFFFFF,stroke:#9AA0A8,stroke-width:1px,color:#2B3038
    class PM,D mine
    class P shared
    class M,W plain
```

<p align="center"><sub>Thick red border = my part · red dashed = done with teammates · gray = teammates' part</sub></p>

**What I did**

- **Schedule · owners** — In MS Project I gave each task an owner and a due date and checked progress every week. I adjusted the schedule so no teammate was overloaded.
- **Confirming direction early** — I summed up progress like a report and, on behalf of the team, had the professor confirm our direction, so teammates could focus on their own work.
- **PM documents** — I wrote the team charter, proposal, initial development plan and final development report, and gathered the documents each role wrote.
- **CT data collection · preprocessing** — I collected anonymized lung CTs from a public archive (TCIA) and took part in preprocessing with the engineer teammates.

Two engineer teammates handled the AI model design · training and the web screens.

<img src="docs/readme/schedule_en.png" width="100%" alt="The MS Project schedule redrawn by phase. Proposal Mar 3 to 17, analysis Mar 5 to Apr 21 with the midterm, design Apr 8 to Jun 9, build May 19 to Jun 9, test and close Jun 2 to 4, final presentation Jun 16. PM documents I wrote: charter, proposal and initial plan, final report. Preprocessing with teammates in May. On the right: 88 items, 12 meetings, 100% complete">

<p align="center"><sub>15-week schedule — redrawn by phase from the MS Project schedule in the slides.</sub></p>

<table>
<tr><th width="90" align="left">Situation</th><td>Six people had 15 weeks to finish everything from CT data collection to the AI model, web screens and 21 deliverables.</td></tr>
<tr><th align="left">Action</th><td>With little time, I put <b>AI accuracy · processing logic first</b> and design later. A late change of direction would push back the whole schedule, so I had the professor confirm our direction first.</td></tr>
<tr><th align="left">Result</th><td>All tasks were done at <b>100% complete in MS Project</b> before the June 16 final presentation, and the project won the <b>Excellence Award</b> at the Design-Course Showcase.</td></tr>
</table>

## 4. Results and limits

| Item | Result |
|---|---|
| Web | A **Streamlit web page**: upload a CT zip → nodule probability · 3D view · slice viewer · save the 3D file (OBJ) |
| Schedule | 88 items in MS Project, **100% complete**, final presentation Jun 16, 2025 |
| Deliverables | 5 of 21 are PM documents (charter · proposal · initial development plan · final development report · MS Project) |
| Model test (by teammates) | 171 of 234 test CTs (73.1%) — 160 of 176 CTs with nodules, 11 of 58 CTs without |
| Award | Design-Course Showcase, **Excellence Award** (2025-1) |

> [!WARNING]
> **Limits** — Only 11 of 58 CTs without a nodule were predicted correctly. CTs with nodules outnumbered those without by 3 to 1, so predictions leaned to one side; we stated this as a limit in the presentation and put better "no nodule" accuracy in the next plan. As a reference tool and not a diagnosis, the screen always shows a notice that an accurate diagnosis must rely on a specialist's reading.

## 5. Review

With little time, I put AI accuracy and processing logic first and design after, and learned **how to plan a schedule by priority**. I also learned that **to hand work to teammates, I need to understand that work well**.

**If I did it again**, I would check the ratio of CTs with and without nodules while collecting data, and deal with the imbalance early in the schedule.

## Code and running it

| Location | Contents |
|---|---|
| [`src/test2.py`](src/test2.py) | Streamlit web — CT preprocessing · model loading · 3D viewer · slice viewer |
| [`models/`](models/) | Trained model weights (Git LFS) |
| [`notebooks/`](notebooks/) | Training · inference notebooks and the training log |
| [`data_sample/`](data_sample/) | One sample pair for checking that the code runs |

This is the code as of the June 2025 presentation. The training data (LIDC-IDRI) is not included because of its size, and the paths in the code are masked school PC paths that you need to change for your environment. Get the weights with `git lfs pull`, then run `streamlit run src/test2.py`. I have not checked whether it runs in a current environment.

## More

| Document | Contents |
|---|---|
| [Full&nbsp;project&nbsp;notes](docs/project-notes.en.md) | The entire previous README (model structure · dataset · performance · deliverables · schedule) |
| [My&nbsp;PM&nbsp;documents](docs/deliverables_authored_by_kim_taekyoung.pdf) | Charter · proposal · initial development plan · final development report I wrote (27 pages, in Korean) |
| [Demo&nbsp;video](assets/videos/demo_main.mp4) · [Web&nbsp;recording](assets/videos/demo_streamlit_recording.mp4) | 33 s · 1 min 26 s |
| [Slides](docs/presentation_final_redacted.pptx) | Final presentation (44 slides with appendix, in Korean) |
| [L-POT](https://github.com/MoriochoRadio/AILungandLiver) | Semester 2, which continued this project — a desktop program extended to liver CT |

## Team

| Role | Work |
|---|---|
| **PM Taekyoung Kim** | **Schedule · owners · due dates (MS Project), charter · proposal · initial development plan · final development report, slides, CT data collection** |
| 5 teammates (CM · QA1 · QA2 · ENG1 · ENG2) | Document · configuration management, quality · risk management and testing, AI model design · training and web screens (ENG1 · ENG2) |
| Together | CT preprocessing (implemented by ENG1 · ENG2) |

<sub>Teammates' names are masked · Konyang University, Dept. of Medical IT Engineering, 2025 Convergence Design · [Apache License 2.0](LICENSE.md)</sub>
