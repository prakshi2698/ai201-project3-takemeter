# TakeMeter — Classifying Discourse Quality in r/nba

A fine-tuned DistilBERT classifier that labels r/nba comments as **`analysis`**, **`hot_take`**, or **`reaction`**, compared against a free zero-shot baseline (`facebook/bart-large-mnli`).

## 1. Community Choice & Reasoning

I chose **r/nba**. It is high-volume, text-heavy, and the discourse quality varies enormously *within the same thread*: a single post-game thread contains rigorous statistical breakdowns, confident unsupported opinions, and pure emotional reactions side by side. That natural spread maps cleanly onto a classification task, and the distinction between a "hot take" and "actual analysis" is one r/nba regulars already make informally — so the labels reflect a real community norm rather than an invented one.

## 2. Label Taxonomy

Three mutually exclusive labels; every comment gets exactly one.

| Label | Definition | Example 1 | Example 2 |
|-------|-----------|-----------|-----------|
| `analysis` | A structured argument backed by specific, verifiable evidence (stats, history, tactics) where the evidence does the reasoning. | "Jokic averages a 30-13-10 in the playoffs while drawing two defenders; Denver's offensive rating drops 18 points when he sits." | "Boston's switch scheme dies vs Embiid because no one holds position — that's why the 76ers shot 8 more FTs a game." |
| `hot_take` | A bold, confident opinion stated without genuine evidence (or with one decorative/cherry-picked stat). Asserts rather than argues. | "Luka is already top-5 all time and it's not even close." | "The Warriors dynasty is the most overrated era in NBA history — anybody could've won with that roster." |
| `reaction` | An immediate emotional response to a moment; little/no argument — expresses a feeling, not a basketball claim. | "BRO WHAT WAS THAT SHOT. I'm shaking. I can't breathe." | "Nooooo not again. Every year man. I'm done with this team." |

Full definitions and edge-case decision rules are in [`planning.md`](planning.md).

## 3. Data Collection & Annotation

- **Source:** Public comments from r/nba and r/nbadiscussion via Reddit's public RSS feeds (the JSON API 403s), collected with [`collect_reddit.py`](collect_reddit.py). Public content only.
- **Labeling process:** Comments got a rough first-pass guess from a free local heuristic ([`prelabel_local.py`](prelabel_local.py), no API), then **every label was reviewed and corrected by hand** (38% of the heuristic labels were changed). The file keeps a `prelabel` column so overrides are tracked.
- **Final dataset:** `takemeter_dataset.csv` — 325 labeled examples (356 scraped, 31 bot/mod/off-topic rows dropped).

**Label distribution (full dataset):**

| Label | Count | % |
|-------|-------|---|
| `hot_take` | 197 | 60.6% |
| `analysis` | 94 | 28.9% |
| `reaction` | 34 | 10.5% |

No label exceeds 70%. `reaction` is underrepresented because the data came from r/nbadiscussion (an analytical sub where in-the-moment emotional comments are rare). I deliberately kept all 3 labels and treat the `reaction` shortage as a documented finding — see the evaluation reflection on low `reaction` recall.

**3 genuinely difficult examples (and my decisions):**

1. *"Agreed but 2.5 million in assets isn't much when you consider he made 116 mil… He should have an investment account worth like 10 million bucks… They mention 667 bucks in monthly investment income from a Buffalo Wild Wings. Thats nothing."* — between `analysis`/`hot_take`. **Decided `analysis`** because the specific verifiable numbers ($2.5M, $116M, $10M, $667) do the reasoning — strip the opinion framing and the figures still make the argument.
2. *"Damn over $116 million… How do you blow $50M in half a lifetime? I'll never understand it."* — between `reaction`/`hot_take`. **Decided `reaction`** because the dominant function is in-the-moment amazement ("Damn", "I'll never understand it"); the number is incidental to the feeling.
3. *"…the immediate turnaround of his 3p shooting was crazy once he got to Portland. I'm legitimately happy when the ball is in his hands…"* — between `analysis`/`reaction`. **Decided `analysis`** because, despite the emotional phrasing, the point rests on specific player-development evidence (Thybulle's post-trade 3P% jump and role change).

## 4. Fine-Tuning Approach

- **Base model:** `distilbert-base-uncased` (HuggingFace).
- **Setup:** HuggingFace `Trainer`, 70/15/15 stratified train/val/test split, max sequence length 256, `load_best_model_at_end` on macro-F1.
- **Key hyperparameter decision:** I trained for **5 epochs instead of the default 3**. With only ~200 examples and a subtle `analysis`↔`hot_take` boundary, 3 epochs underfit (val macro-F1 still rising); 5 epochs plus best-checkpoint selection on validation macro-F1 gave more passes over the rare `analysis` class without locking in an overfit model. Learning rate (2e-5) and batch size (16) kept as standard DistilBERT defaults.

## 5. Baseline (Zero-Shot)

- **Model:** `facebook/bart-large-mnli` zero-shot classification (runs free in Colab, no API/quota).
- **Why this baseline:** it has had **no task-specific training** on my labels — it classifies each comment against natural-language descriptions of the three labels via NLI. This measures how hard the task is for a general model with zero training, which is exactly what a baseline is for.
- **How collected:** every test-set comment scored against the three label descriptions; the top-scoring label is taken as the prediction (Section 5 of the notebook).
- *Note:* I originally planned a Groq `llama-3.3-70b-versatile` zero-shot baseline, but exhausted the free daily token quota during annotation, so I used the free in-Colab zero-shot model instead (same zero-shot purpose, no quota). An optional Groq baseline cell (Section 5B) is included for anyone with quota.

## 6. Evaluation Report

Test set: 49 comments (hot_take 30, analysis 14, reaction 5).

**Overall accuracy**

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| Zero-shot baseline (bart-large-mnli) | 0.510 | 0.333 |
| Fine-tuned DistilBERT | **0.694** | **0.432** |

Fine-tuning beat the zero-shot baseline on both accuracy (+0.18) and macro-F1 (+0.10), meeting my minimum success criterion.

**Per-class metrics — Fine-tuned DistilBERT**

| Label | Precision | Recall | F1 |
|-------|-----------|--------|----|
| `analysis` | 0.833 | 0.357 | 0.500 |
| `hot_take` | 0.674 | 0.967 | 0.795 |
| `reaction` | 0.000 | 0.000 | 0.000 |

**Per-class metrics — Zero-shot baseline (bart-large-mnli)**

| Label | Precision | Recall | F1 |
|-------|-----------|--------|----|
| `analysis` | 0.000 | 0.000 | 0.000 |
| `hot_take` | 0.611 | 0.733 | 0.667 |
| `reaction` | 0.231 | 0.600 | 0.333 |

Interesting contrast: the two models fail on *opposite* classes. The zero-shot baseline never gets `analysis` right but catches some `reaction`; the fine-tuned model is strong on `analysis` precision but never predicts `reaction` at all.

**Confusion matrix — Fine-tuned DistilBERT** (rows = true, cols = predicted). Also committed as `confusion_matrix.png`.

| true \ pred | analysis | hot_take | reaction |
|-------------|----------|----------|----------|
| **analysis** | 5 | 9 | 0 |
| **hot_take** | 1 | 29 | 0 |
| **reaction** | 0 | 5 | 0 |

The `reaction` column is entirely zero — the model **never predicts `reaction`**. Almost all errors flow *into* `hot_take`: 9 of 14 `analysis` and all 5 `reaction` examples were called `hot_take`.

### 3 Wrong Predictions — Analysis

1. **Text:** *"Fox is 6 2.25 barefoot, so about 6 3.75 in shoes. Julian is 6 6.5 barefoot - about the same as Carter Bryant and Harrison Barnes…"* — true `analysis`, predicted `hot_take` (conf 0.523).
   **Why it failed:** this is dense, specific, verifiable data (exact heights) — textbook `analysis` — but it's phrased flatly with no argumentative connective tissue ("because", "that's why"). The model seems to associate `analysis` with explicit reasoning markers rather than the mere presence of evidence, so a bare list of facts gets dumped into the majority `hot_take` class.
2. **Text:** *"…plumpee had some crazy kyrie type dribble Move he did in transition lol. Shit was nutty"* — true `reaction`, predicted `hot_take` (conf 0.654).
   **Why it failed:** this is a pure emotional `reaction` ("lol", "Shit was nutty"), but the model has no functioning `reaction` decision region (only 5 reaction examples in test, ~24 in train), so it defaults to `hot_take`. This is a data-distribution problem, not an ambiguity problem.
3. **Text:** *"The $16m they are paying those 3 plus the $7m they are paying Sochan… could have been used to go after someone like Dosunmu…"* — true `hot_take`, predicted `analysis` (conf 0.530).
   **Why it failed:** this is the *only* example pulled into `analysis` — and it's an opinion that happens to contain dollar figures. The model keyed on the numbers ($16m, $7m) as an `analysis` signal even though the comment is speculative roster-building opinion, not evidence-backed reasoning. Confirms the model treats "contains numbers" as a proxy for `analysis`.

**Dominant error pattern:** almost every error is **X → `hot_take`** (the majority class): 9/14 `analysis` and 5/5 `reaction` collapse into `hot_take`, and the model never outputs `reaction`. This is primarily a **data-distribution problem** — `hot_take` is 61% of the data and `reaction` only 10%, so the model maximizes accuracy by defaulting to `hot_take` and never risking the rare class. It's secondarily a **boundary problem**: the analysis↔hot_take confusion shows the model learned "explicit reasoning words / dense numbers ⇒ analysis" rather than "genuine evidence ⇒ analysis." To fix it I would (a) collect far more `reaction` examples (e.g. from r/nba game threads) to lift it above ~20%, and (b) add class weighting or oversampling so the model is penalized for ignoring the minority class.

### Sample Classifications (fine-tuned model)

| Comment | Predicted | Confidence | Comment on prediction |
|---------|-----------|------------|------------------------|
| "Jokic averages 30-13-10 in the playoffs while drawing two defenders; Denver drops 18 pts/100 when he sits." | `analysis` | 0.463 | ✅ correct |
| "Luka is already top 5 all time and it's not even close." | `hot_take` | 0.675 | ✅ correct — bold ranking, no evidence |
| "BRO WHAT WAS THAT SHOT I'm shaking I can't breathe right now" | `hot_take` | 0.584 | ❌ should be `reaction`; model has no reaction region |
| "Refs handed them that game, worst officiating I've ever seen" | `hot_take` | 0.646 | ✅ correct under our rule (asserted stance) |
| "Boston's switch scheme dies vs Embiid because no one can hold position, that's why the FT gap was 8 a game." | `hot_take` | 0.609 | ❌ should be `analysis`; flat-toned evidence missed |

**Why one correct prediction is reasonable:** the Jokic comment is predicted `analysis` because it contains specific, verifiable numbers (30-13-10, -18 net rating) that carry the argument — exactly the signal the `analysis` definition targets. Notably its confidence is only 0.463 (the model is far less certain about `analysis` than about its default `hot_take`), which is consistent with `analysis` being the harder, under-trained class. The two ❌ rows are live demonstrations of the failure modes from the error analysis: the emotional comment collapses to `hot_take` (no `reaction` region), and a genuinely analytical comment is missed because its evidence is stated flatly.

## 7. Reflection — What the Model Learned vs. What I Intended

I intended the model to detect **the presence of genuine evidence** — to separate an argued claim from a bare opinion or a feeling. What it actually learned is closer to two cheap shortcuts: (1) **"when unsure, say `hot_take`"** — the majority class (61% of the data), which is why 9/14 `analysis` and 5/5 `reaction` examples collapsed into it; and (2) **"numbers and explicit reasoning words ⇒ `analysis`"** — a surface proxy, shown by the one `hot_take` it misread as `analysis` purely because it contained dollar figures, and by the dense-but-flat height-data comment it *missed* because it lacked "because"/"that's why" connectives.

The biggest gap is `reaction`: I intended a three-way distinction, but with only ~24 training and 5 test `reaction` examples the model built **no decision region for it at all** (the entire `reaction` column of the confusion matrix is zero). So the boundary it captured is really a two-class one (analysis vs hot_take) keyed on superficial evidence-markers, and it overfit to the class prior rather than learning what "a good take" actually is — which is the honest limit of training a subjective classifier on 325 imbalanced examples.

## 8. Spec Reflection

- **How the spec helped:** writing explicit edge-case decision rules *before* annotating (the "decorative stat ⇒ hot_take" rule) kept my analysis/hot_take labels consistent. That consistency is why the model's errors are interpretable — the analysis→hot_take confusion reflects a real boundary the model couldn't learn, not random labeling noise.
- **How my implementation diverged:** I used a self-contained notebook instead of the starter, and I replaced the planned Groq zero-shot baseline with a free in-Colab zero-shot model (`facebook/bart-large-mnli`) after exhausting Groq's free daily token quota during annotation. I also trained 5 epochs instead of the default 3. The divergence didn't change the conclusion — the baseline still showed fine-tuning helped — but it did make the project reproducible by anyone with no API key.

## 9. AI Usage

1. **Label stress-testing (Claude):** I gave Claude the three label definitions and asked it to generate boundary posts that sit between labels. The cases it produced (an opinion carrying a single cherry-picked stat; an emotional comment containing a real number) led me to add the explicit decision rules in `planning.md` §3 — specifically the "decorative/cherry-picked stat ⇒ hot_take" and "venting dominates ⇒ reaction" rules — before I annotated.
2. **Annotation assistance (heuristic + Claude):** I first attempted Groq `llama-3.3-70b-versatile` pre-labeling but hit the free daily token cap. I then used a free local heuristic (`prelabel_local.py`) for a first-pass guess and Claude to assist with labeling the full batch against my definitions. I reviewed the result row by row and **changed 38% of the heuristic's labels** (123/325) during review — confirming the heuristic was a starting point, not the final judgment. The `prelabel` column is retained in `comments_to_review.csv` for transparency. Disclosed annotation assistance.
3. **Failure-pattern analysis (Claude):** I pasted `wrong_predictions.csv` and asked for systematic patterns. It surfaced "almost all errors collapse into the majority class `hot_take`" and "the model uses presence-of-numbers as a proxy for analysis." I verified both by re-reading the misclassified examples (the dollar-figure `hot_take`→`analysis` case and the flat height-data `analysis`→`hot_take` case) before writing them up; I kept both patterns because the confusion matrix corroborates them.

## 10. How to Run

**Data collection (local):**
```bash
pip install -r requirements.txt
python collect_reddit.py            # -> raw_comments_unlabeled.csv  (Reddit RSS, no API)
python prelabel_local.py            # -> comments_to_review.csv      (free heuristic first pass)
# review labels by hand, save as takemeter_dataset.csv (columns: text,label,notes)
```

**Fine-tune + evaluate (Colab):** open `TakeMeter.ipynb`, set runtime to **T4 GPU**, run sections 0→9 in order, upload `takemeter_dataset.csv` when prompted. **No API key needed** — the baseline (Section 5) is a free in-Colab zero-shot model. Download `evaluation_results.json` and `confusion_matrix.png`.

**Classify a new post:** run Section 7, then `classify("your comment here")` → `(label, confidence)`.

## Repo Contents
- `planning.md` — full design doc (labels, edge cases, metrics, success criteria, AI plan)
- `TakeMeter.ipynb` — self-contained training + baseline + evaluation notebook
- `collect_reddit.py`, `prelabel_groq.py` — data collection + pre-labeling
- `takemeter_dataset.csv` — final labeled dataset (you create this)
- `evaluation_results.json`, `confusion_matrix.png` — outputs from Colab
