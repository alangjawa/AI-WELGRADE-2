# AI-WELGRADE 4.0.4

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

The session dashboard stays in the browser tab only; download the CSV before closing the tab. Work that a student submits for lecturer verification (since 4.0) is stored in a private database and stays there until an administrator deletes it.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## AI models (version 4.0.4)

Since 4.0.2 the models run on ONNX Runtime instead of TensorFlow. The weights are the same; on 39 test photos the grades and marks were identical, with much less memory used.

| Model | File | What it does | Test result |
|---|---|---|---|
| PBS specimen model | mig_welding_lite_model.onnx | Good / Moderate / Bad, 6 views of the photo | (original model) |
| Defect checker | weld_defect_guard.onnx | Good vs bad weld; combined with the PBS model into one defect score (the overall grade) | 84% accuracy on its own test set |
| Retrained 'bad' detector (new in 3.3) | weld_grading_bad_head.npz / .json | Grading layer on the PBS specimen model + defect checker features, retrained on the laptop from PBS lecturer-graded coupons (the photos are not in this repo); reports Bad when it is at least 70% sure | Fair test, one coupon left out at a time, 55 PBS photos: 43/55 correct grades (78%) vs 40/55 (73%) without it |
| Defect gate | weld_defect_gate.onnx | EfficientNetV2-B0, defect vs no defect; confirms each marked area | 89.3% accuracy, AUC 0.95 (1,578 unseen crops; the v2.3 checker scored 68.9% on the same crops) |
| Defect-type finder | weld_defect_types.onnx | EfficientNetV2-B0; names porosity, spatter, undercut, burn-through, crack, lack of fusion / cold lap and uneven bead / humping | 88.7% accuracy (2,053 unseen crops) |
| Lecturer-trained marker (3.1, retrained in 4.0.4) | weld_defect_marks_head.npz / .json | Small layer on the type finder, retrained on PBS lecturers' red-box marks (spatter, lack of fusion / incomplete weld, uneven bead, undercut) plus augmented copies (rotate, shear, flip, contrast, sharpness, brightness, colour tone); 3.2 adds a spatter-spot finder (round spatter balls / pits beside the bead, found by shape on the steel plate only) | Fair test, tested welds left out of training, 64 workshop photos with 103 lecturer boxes: finds 56 boxes (4.0.3: 44); 1 false mark on 13 photos where the lecturer rejected the marks or graded a clean weld (4.0.3: 11) |

How marking works: the app first finds the weld bead, then scans only the bead and its toes. Since 3.1, spatter, lack of fusion, uneven bead and undercut are marked by the lecturer-trained marker (only when it is at least 90% sure); since 3.2 a spatter-spot finder also marks clear spatter balls, and since 4.0.4 the lecturer-trained marker must agree with each of them. On a weld graded Good only the clearest spatter is marked (at most 2 marks). Porosity, crack and burn-through still come from the type finder, and only on welds not graded Good. Spatter is checked only in the HAZ, about 20 mm either side of the weld (taken as 2 bead widths, assuming a 10 mm SMAW cap); spatter further out is ignored, and the HAZ limits are drawn as dashed lines. All times are Malaysia time (UTC+8). An area is marked only when the defect-type finder and the defect gate agree. Crack and burn-through are not marked on a weld graded Good. Marks are for the student and instructor to confirm on the real weld. Crater and misalignment are not detected by AI; they stay on the visual checklist. The finder misses about 4 in 10 undercuts.

How the figures were measured: 45,100 labelled images from 14 datasets turned out to be only 3,557 different photos (many re-uploads). Duplicates were grouped first, then the photos were split 76/12/12 into train / validation / test, so no test photo, or any copy of it, was seen in training. Model choices were made on validation; the test set was used once.

The overall grade still uses the v2.2 defect checker: on 15 instructor-graded PBS SMAW coupons it graded 11 correctly, against 9 for the new gate, which was trained on public data that has no "moderate" grade.

### Training data credits

Roboflow Universe, CC BY 4.0:
- WDD 3, by Weld defect Detection (weld-defect-detection-onlal)
- welding defect, by Delvin (delvin-9qaxw)
- m, by welding-qdnjc
- Welding Defects Classification, by test-vc3sn
- weld-defect, by ikkj-ulyxs
- Welding Defects, by welding-lcman
- Welding Quality, by madhanml
- weld, by rytra
- weld defect, by 0-mrw3b
- Welding_Defect_Detection, by nsit
- Welding, by jakapat-w47lo
- weld defects, by yolov8-daldb
- welding, by test-bufiz

CC0:
- Welding Defect - Object Detection, by sukmaadhiwijaya

The datasets are not stored in this repository; only the trained models are. The PBS lecturer-marked photos stay with the polytechnic; only the trained layer (numbers, no images) is here.

## Limitation

AI-WELGRADE performs external visual image classification only. It does not assess internal penetration, internal fusion, metallurgical properties or weld strength. Every score is preliminary and must be verified by an instructor.

