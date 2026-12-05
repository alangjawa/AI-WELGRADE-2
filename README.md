# AI-WELGRADE 2.3

AI-Based Visual Welding Assessment and Rubric Scoring System, with a new futuristic interface.

The AI model, image pre-processing, rubric scoring, feedback text and confidence rules are the same as the first version (https://ai-welgrade.streamlit.app/). The interface, dashboard and learning content are new.

## Pages

| Page | What it does |
|---|---|
| Command Center | Home dashboard: AI engine status, session figures, how it works, class examples, photo tips |
| Assess Weld | 4-step flow, automatic photo check, confidence gauge, rubric bars, analysis log, PDF report with instructor signature lines |
| Dashboard | Every weld assessed in the session: class mix, average score and confidence, welds needing review, score trend, CSV download |
| Learning Hub | Rubric guide, common MIG defects with causes and fixes, photo guide, confidence bands, related standards |
| About | Innovation impact, CITEC 2027 theme alignment, model information, limitation |
| Feedback | CQI evaluation form |

Session results stay in the browser tab only; download the CSV before closing the tab.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## AI models (version 2.3)

| Model | File | What it does | Test result |
|---|---|---|---|
| PBS specimen model | mig_welding_lite_model.keras | Good / Moderate / Bad, 6 views of the photo | (original model) |
| Defect checker | weld_defect_guard.keras | Good vs bad weld; combined with the PBS model into one defect score | 84% accuracy, AUC 0.94 |
| Defect-type finder | weld_defect_types.keras | Scans the photo and names and marks porosity, spatter, undercut, burn-through, crack and lack of fusion / cold lap | 88% accuracy (crack weak: few examples) |

A defect is marked only when the defect-type finder and the defect checker agree. Marks are for the student and instructor to confirm on the real weld. Uneven bead, crater and misalignment are not detected by AI; they stay on the visual checklist.

### Training data credits

- WDD 3, by Weld defect Detection, Roboflow Universe, CC BY 4.0
- welding defect, by Delvin, Roboflow Universe, CC BY 4.0
- Welding Defect - Object Detection, by sukmaadhiwijaya, CC0

The datasets are not stored in this repository; only the trained models are.

## Limitation

AI-WELGRADE performs external visual image classification only. It does not assess internal penetration, internal fusion, metallurgical properties or weld strength. Every score is preliminary and must be verified by an instructor.
