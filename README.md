[README.md](https://github.com/user-attachments/files/35724227/README.md)
# VisualGuidedLearn-# Run the article's pipeline on your own video

## 1. Install (Python 3.9+, ffmpeg on PATH)
    python -m venv .venv && source .venv/bin/activate      
    # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
First run downloads CLIP ViT-B/32 (~600 MB) and the Whisper "small" model (~500 MB). A GPU helps; CPU works for videos of a few minutes.

## 2. Run
Lecture (UC1-style, strict profile):

    python video_temporal_guardrails.py --video lecture.mp4 --queries-file examples/queries.txt \
        --audience-minors --latency-ms 5000 --educational-channel --out out_uc1

Live commentary (UC2-style):

    python video_temporal_guardrails.py --video match.mp4 --queries "team celebrates a goal" \
        --budget 128 --ocr --render-redacted --out out_uc2

Egocentric procedure (UC3-style):

    python video_temporal_guardrails.py --video shift.mp4 --procedure-file examples/procedure_steps.txt \
        --queries "the valve is isolated" --out out_uc3

Add `--gt-file examples/gt_template.json` (your own times, in seconds) to get R@0.3/0.5/0.7 and mIoU
for the memory method vs uniform sampling vs the offline baseline (Table 5 of the article).
Use `--transcript my.srt` to skip ASR, `--names-file names.txt` to force names to be anonymised,
`--lexicon examples/lexicon_extra.json` to extend the profanity lexicon, `--language hi` for Hindi ASR.

## 3. Outputs (in --out)
| file | what it is | article section |
|---|---|---|
| report.json | every number (memory, grounding, tracks, guardrails, red team) | 6.1-6.6 |
| summary.md | human-readable summary | - |
| events.csv | each profane event: severity, context, p(harm), action, latency (token masked) | 6.4-6.5 |
| transcript_redacted.srt | anonymised + bleeped transcript | 6.6 |
| figures/query_k.png | relevance timeline per query with 3 methods | Fig. 2 |
| figures/segmentation.png | online CUSUM change points | 6.1 |
| figures/semantic_trajectory.png, entity_tracks.png | trajectories (KF/RTS) | Fig. 4 |
| figures/risk_timeline.png | p(harm) per event, channel risk, escalation | Fig. 9 |
| figures/red_team.png | attack success by obfuscation family + benign FPR | Fig. 6 |
| redacted.mp4 | faces blurred, profanity bleeped (with --render-redacted) | - |

## 4. Notes
* Change points use a robust z-score CUSUM by default (`--cusum-mode z`, kappa=6, h=12), which makes the
  thresholds independent of the encoder. `--cusum-mode abs` reproduces the article's Eq. 4 with warm-up calibration.
  Too many segments: raise `--h`; too few: lower it.
* Grounding answers with `confidence: low` (z < 2) mean no retained segment stands out; treat them as "not found".
* The context-model coefficients are the article's defaults fitted on synthetic data. Label a few hundred
  events from your domain and refit before relying on p(harm).
* Process only video you have the right to use. Outputs contain placeholders and anonymous track IDs only.

## 5. Citation
Kiran L.N. Eranki, Language-Guided Temporal Understanding of Long-Form and Streaming Video: A Mathematical Framework for Grounded Red-Team Evaluation across Three Use Cases. Discover Computing, 2027
