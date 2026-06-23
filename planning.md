# TakeMeter — Planning

## 1. Community

**Community:** r/nba (the main NBA subreddit on Reddit).

**Why this community:** r/nba is high-volume, text-heavy, and the discourse varies enormously in quality within a single comment thread. During games and in post-game threads, the *exact same topic* produces three very different kinds of comment: rigorous statistical/tactical breakdowns, confident unsupported hot takes, and pure in-the-moment emotional reactions. That natural spread is what makes it a good classification target — the labels below correspond to distinctions r/nba regulars already make informally ("that's just a hot take" / "actual analysis" / "lol the reactions in the game thread").

## 2. Labels (3 labels, mutually exclusive, exhaustive)

I use **3 labels**. Every comment is assigned exactly one.

### `analysis`
**Definition:** The comment makes a structured argument backed by specific, verifiable evidence — statistics, historical comparison, or concrete tactical observation — where the evidence actually does the reasoning rather than decorating an opinion.

**Examples:**
1. "People forget Jokic is averaging a 30-13-10 in the playoffs while drawing two defenders every possession. His assist numbers jump because Denver runs everything through the elbow — when he's off the floor their offensive rating drops by 18 points."
2. "Boston's switch-everything scheme works against teams without a true post threat, but against Embiid it falls apart because they have no one who can hold position. That's why the 76ers shot 8 more free throws per game in that series."

### `hot_take`
**Definition:** A bold, confident opinion or ranking stated *without* genuine supporting evidence — the claim might be true, but the comment asserts rather than argues (or uses one cherry-picked, decorative stat to sound credible).

**Examples:**
1. "Luka is already a top-5 player of all time. It's not even close and y'all will see in 5 years."
2. "The Warriors dynasty is the most overrated era in NBA history. They had three Hall of Famers, anybody could've won with that roster."

### `reaction`
**Definition:** An immediate emotional response to a specific event or moment, with little to no argument — the comment is expressing a feeling, not making a claim about basketball.

**Examples:**
1. "BRO WHAT WAS THAT SHOT. I'm shaking. I cannot breathe right now."
2. "Nooooo not again. Every single year man. I'm done with this team I swear."

## 3. Hard Edge Cases & Decision Rules

These are the cases that genuinely sit between two labels. Decision rules written *before* annotation:

**Edge case A — opinion with one decorative stat (`hot_take` vs `analysis`):**
> "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."
**Rule:** If the evidence is specific, verifiable, and would still support the claim with the opinion-framing removed → `analysis`. If the stat is vague, cherry-picked, or decorative (just enough to sound credible) → `hot_take`. The example above is a single selected stat with accusatory framing → **`hot_take`**.

**Edge case B — emotional reaction that contains a mini-claim (`reaction` vs `hot_take`):**
> "THAT travel was insane, refs literally handed them the game, worst officiating I've ever seen."
**Rule:** If the dominant function is venting emotion in the moment → `reaction`, even if a claim is embedded. If the comment is primarily asserting a stance meant to be debated → `hot_take`. The example is in-the-moment venting → **`reaction`**.

**Edge case C — analysis-shaped but evidence is fabricated/unverifiable (`analysis` vs `hot_take`):**
> "Statistically Westbrook is a net negative every season, the numbers prove it."
**Rule:** "The numbers prove it" with *no actual number* is not evidence. Analysis requires the specific evidence to be present in the comment → **`hot_take`**.

(At least 3 more real difficult cases discovered during annotation will be added below in **Section 8** as I label.)

## 4. Data Collection Plan

- **Source:** Public comments from r/nba via Reddit's public JSON API (top/hot posts + post-game/game threads), collected with `collect_reddit.py`. Public content only.
- **Target:** ~240 comments collected, trimmed to a clean 210–230 labeled, aiming for **at least 60–70 per label** (no label above 70%, target ≥20% each).
- **Pre-labeling:** Use Groq `llama-3.3-70b-versatile` to pre-label via `prelabel_groq.py`, then **manually review and correct every label**. Disclosed in README AI usage.
- **Underrepresented label fix:** `reaction` is easiest to over-collect from game threads; `analysis` is rarest. If `analysis` < 20% after first pass, I'll specifically scrape r/nbadiscussion and detailed post-game-thread top comments (which skew analytical) until balanced.

## 5. Evaluation Metrics

- **Overall accuracy** — headline number, but insufficient alone because classes may be imbalanced and accuracy hides per-class failure.
- **Per-class precision / recall / F1** — the real signal. I specifically care about **`analysis` recall** (does the model actually catch genuine analysis, the rarest and most valuable class?) and the **`analysis`↔`hot_take` confusion**, which is the hard boundary.
- **Confusion matrix** — to see *direction* of errors (e.g., analysis predicted as hot_take).
- **Macro-F1** — single fair number across classes that isn't dominated by the majority class.

Why these: the task is subjective and the boundary I most care about (analysis vs hot_take) is exactly where accuracy is least informative, so per-class F1 + the confusion matrix are the metrics that tell me whether the model learned the *distinction I care about*.

## 6. Definition of Success

- **Minimum viable:** Fine-tuned model beats the zero-shot Groq baseline on overall accuracy AND macro-F1 on the held-out test set.
- **Genuinely useful threshold:** macro-F1 ≥ 0.70 with no single class F1 ≈ 0, and `analysis` recall ≥ 0.65 (it actually flags good takes).
- **Deployment-worthy:** the above, plus confidence scores that are at least roughly calibrated (high-confidence predictions are right more often than low-confidence ones).

## 7. AI Tool Plan

- **Label stress-testing:** Before annotating, I gave Claude my 3 label definitions + edge-case rules and asked for 8 boundary posts. Any I couldn't classify cleanly triggered a definition tightening (this produced edge cases A–C above).
- **Annotation assistance:** I attempted Groq `llama-3.3-70b-versatile` pre-labeling but hit the free-tier daily token cap, so I switched to a free local heuristic pre-labeler (`prelabel_local.py`, no API) as a starting suggestion. Every pre-label is reviewed and corrected by hand; the CSV keeps a `prelabel` column so I can report the override rate. Groq quota is reserved for the required zero-shot baseline. Disclosed in README.
- **Failure analysis:** After fine-tuning, I'll paste the misclassified test examples into Claude and ask for systematic patterns (label pair, post length, sarcasm), then verify each pattern by re-reading the examples before writing it up.

## 8. Hard Annotation Decisions Found During Labeling

1. **Comment:** *"Agreed but 2.5 million in assets isn't much when you consider he made 116 mil in the nba… He should have an investment account worth like 10 million bucks with those kind of earnings. They mention 667 bucks in monthly investment income from a Buffalo Wild Wings. Thats nothing."* — Could be `analysis`/`hot_take`. **Decided: `analysis`** because the specific, verifiable numbers ($2.5M, $116M, $10M, $667) are doing the reasoning, not just decorating an opinion — remove the opinion framing and the figures still make the argument.
2. **Comment:** *"Damn over $116 million. Let's just round that down to $50m after taxes… How do you blow $50M in half a lifetime? I'll never understand it."* — Could be `reaction`/`hot_take`. **Decided: `reaction`** because even though it does quick math, the dominant function is in-the-moment amazement ("Damn", "I'll never understand it"); the number is incidental to the feeling, so per our decision rule (venting dominates → reaction) it's a reaction.
3. **Comment:** *"…the immediate turnaround of his 3p shooting was crazy once he got to Portland. I'm legitimately happy when the ball is in his hands on the perimeter…"* — Could be `analysis`/`reaction`. **Decided: `analysis`** because despite the emotional phrasing, the comment is built on specific player-development evidence (Thybulle's 3P% jump after the trade, role change); the evidence carries the point, so evidence-dominates → analysis.

### Note on label distribution (discovered during annotation)
The data came from r/nbadiscussion, which is an analytical sub, so `reaction` is genuinely rare in the wild: final counts are **hot_take 197 (60.6%), analysis 94 (28.9%), reaction 34 (10.5%)**. This satisfies the hard constraint (no label > 70%) but leaves `reaction` underrepresented. I made a deliberate choice to **keep all 3 labels and treat the `reaction` imbalance as a documented finding** rather than discard the label — I expect the fine-tuned model to have low `reaction` recall, which I will analyze in the evaluation (it reflects a real property of the community's discourse, not a labeling error).

## 9. Stretch Features (update before starting each)

- [ ] Inter-annotator reliability (Cohen's kappa on 30+ examples)
- [ ] Confidence calibration
- [ ] Systematic error-pattern analysis
- [ ] Deployed interface (notebook `classify()` function / Gradio)
