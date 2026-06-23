"""
prelabel_groq.py — use Groq (llama-3.3-70b-versatile) to PRE-label your scraped comments.

You MUST review and correct every label afterward. This only speeds up the first pass.

Run locally:
    pip install groq pandas
    export GROQ_API_KEY=your_key_here        # do NOT commit your key
    python prelabel_groq.py

Input:  raw_comments_unlabeled.csv  (column: text)
Output: comments_to_review.csv      (columns: text, prelabel, label, notes)
        -> open in Excel/Sheets, fix the `label` column, fill `notes` for hard cases.

The labeled file you submit must be `takemeter_dataset.csv` with columns: text,label,notes
"""

import os
import time
import pandas as pd
from groq import Groq

client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "llama-3.3-70b-versatile"

LABELS = {"analysis", "hot_take", "reaction"}

SYSTEM = """You classify r/nba comments into exactly one of three labels.

analysis = a structured argument backed by specific, verifiable evidence (stats,
  historical comparison, concrete tactical observation) where the evidence does the
  reasoning, not just decoration.

hot_take = a bold, confident opinion or ranking stated WITHOUT genuine supporting
  evidence. The claim may be true but the comment asserts rather than argues. One
  vague or cherry-picked decorative stat still counts as hot_take.

reaction = an immediate emotional response to a moment, little or no argument — the
  comment expresses a feeling, not a basketball claim.

Rules:
- If a stat is specific and verifiable and would support the claim on its own -> analysis.
- If the comment is mainly venting emotion in the moment -> reaction (even if a claim is embedded).
- "the numbers prove it" with no actual number -> hot_take.

Output ONLY the single label: analysis OR hot_take OR reaction. No other text."""


def classify(text: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_tokens=5,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
        ],
    )
    out = resp.choices[0].message.content.strip().lower()
    for lab in LABELS:
        if lab in out:
            return lab
    return "hot_take"  # safe fallback; you'll fix these in review


def main():
    df = pd.read_csv("raw_comments_unlabeled.csv")
    prelabels = []
    for i, text in enumerate(df["text"].tolist()):
        try:
            lab = classify(str(text))
        except Exception as e:
            print(f"row {i} error: {e}; retrying after pause")
            time.sleep(5)
            lab = classify(str(text))
        prelabels.append(lab)
        if i % 10 == 0:
            print(f"{i}/{len(df)}  -> {lab}")
        time.sleep(0.4)  # stay under free-tier rate limits

    df["prelabel"] = prelabels
    df["label"] = prelabels      # you edit this column during review
    df["notes"] = ""
    df.to_csv("comments_to_review.csv", index=False)

    print("\nPre-label distribution (BEFORE your review):")
    print(df["prelabel"].value_counts())
    print("\nSaved comments_to_review.csv")
    print("Now: open it, FIX the `label` column row by row, note hard cases,")
    print("then save the reviewed file as takemeter_dataset.csv (keep text,label,notes).")


if __name__ == "__main__":
    main()
