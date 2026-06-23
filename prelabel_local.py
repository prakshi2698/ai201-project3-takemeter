"""
prelabel_local.py — FREE heuristic pre-labeler (no API, no quota).

Gives a rough starting guess for each comment so manual review is faster.
The heuristic is dumb on purpose and WILL be wrong often — you correct every
row by hand in Step 2. This just saves you from typing every label from scratch.

Run:
    python3 prelabel_local.py

Input:  raw_comments_unlabeled.csv  (column: text)
Output: comments_to_review.csv      (columns: text, prelabel, label, notes)
"""

import re
import pandas as pd

# evidence-y signals -> analysis
NUM = re.compile(r"\b\d+(\.\d+)?\s?(%|ppg|rpg|apg|pts|points|rebounds|assists|games?|seasons?|years?)\b", re.I)
ANALYSIS_WORDS = re.compile(r"\b(because|due to|whereas|however|efficiency|rating|per game|per 100|shooting|"
                            r"defensively|offensively|spacing|scheme|lineup|sample size|on/off|stats?)\b", re.I)
# emotional / in-the-moment -> reaction
REACTION_WORDS = re.compile(r"\b(lol|lmao|lmfao|omg|wtf|bruh|bro|crying|shaking|hyped|insane|noooo+|"
                            r"let'?s go|goosebumps|chills|heart|screaming)\b", re.I)
CAPS = re.compile(r"\b[A-Z]{3,}\b")
# bold opinion -> hot_take
TAKE_WORDS = re.compile(r"\b(overrated|underrated|best|worst|goat|top \d|trash|mid|carried|"
                        r"clear(ly)?|never|always|no debate|hot take|unpopular)\b", re.I)


def guess(t: str) -> str:
    has_num = bool(NUM.search(t)) or bool(ANALYSIS_WORDS.search(t))
    emo = len(REACTION_WORDS.findall(t)) + len(CAPS.findall(t)) + t.count("!")
    take = bool(TAKE_WORDS.search(t))

    # short + emotional, little content -> reaction
    if emo >= 2 and len(t) < 120 and not has_num:
        return "reaction"
    # real evidence present -> analysis
    if has_num and len(t) > 60:
        return "analysis"
    # confident opinion words without evidence -> hot_take
    if take:
        return "hot_take"
    # fallbacks
    if emo >= 2:
        return "reaction"
    if has_num:
        return "analysis"
    return "hot_take"


def main():
    df = pd.read_csv("raw_comments_unlabeled.csv")
    df["prelabel"] = df["text"].astype(str).map(guess)
    df["label"] = df["prelabel"]   # you edit this column during review
    df["notes"] = ""
    df.to_csv("comments_to_review.csv", index=False)
    print("Heuristic pre-label distribution (WILL need correcting):")
    print(df["prelabel"].value_counts())
    print(f"\nSaved {len(df)} rows -> comments_to_review.csv")
    print("Open it, FIX the `label` column row by row, save as takemeter_dataset.csv")


if __name__ == "__main__":
    main()
