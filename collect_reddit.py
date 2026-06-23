"""
collect_reddit.py — pull REAL public r/nba comments via Reddit's RSS feeds.

Reddit 403s its JSON API and rate-limits hard, but the public RSS (.rss) feeds work
if you go slowly. This script uses RSS, backs off on 429/empty responses, saves
progress incrementally, and APPENDS+dedupes across runs — so if it gets rate-limited,
just run it again later and it keeps accumulating toward the target.

Run locally:
    pip install requests pandas
    python collect_reddit.py

Output (grows across runs): raw_comments_unlabeled.csv  (column: text)
Then: python prelabel_groq.py  -> review every label -> save as takemeter_dataset.csv
"""

import os
import re
import sys
import time
import requests
import pandas as pd
import xml.etree.ElementTree as ET

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}
NS = {"a": "http://www.w3.org/2005/Atom"}

# discussion-first: nbadiscussion skews analytical; top/week = real debate threads.
SUB_FEEDS = [
    "https://www.reddit.com/r/nbadiscussion/top/.rss?t=month",
    "https://www.reddit.com/r/nbadiscussion.rss",
    "https://www.reddit.com/r/nba/top/.rss?t=week",
    "https://www.reddit.com/r/nba.rss",
]

# Skip pinned AMAs / megathreads / meta posts — they're Q&A and "thanks", not takes.
SKIP_POST = ("ama", "community_home", "megathread", "daily_discussion",
             "free_talk", "moronic_monday", "weekly", "/wiki/")

OUT = "raw_comments_unlabeled.csv"
MIN_LEN, MAX_LEN = 25, 1200
TARGET = 260
POLITE = 5.0          # seconds between requests (Reddit RSS rate-limits fast)


def fetch(url, tries=5):
    """GET with exponential backoff on 429 / empty body."""
    delay = POLITE
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200 and r.text.strip():
                return r.text
            print(f"  [{r.status_code} len={len(r.text)}] backing off {delay:.0f}s  {url}")
        except Exception as e:
            print(f"  err {e}")
        time.sleep(delay)
        delay = min(delay * 1.8, 60)
    return None


def clean(t):
    t = re.sub(r"<[^>]+>", " ", t or "")     # strip html tags from RSS content
    t = re.sub(r"http\S+", "", t)
    t = re.sub(r"&#?\w+;", " ", t)           # leftover html entities
    t = re.sub(r"\s+", " ", t).strip()
    return t


def load_existing():
    if os.path.exists(OUT):
        df = pd.read_csv(OUT)
        rows = df["text"].astype(str).tolist()
        return rows, {r.lower() for r in rows}
    return [], set()


def save(rows):
    pd.DataFrame({"text": rows}).to_csv(OUT, index=False)


def main():
    rows, seen = load_existing()
    print(f"Starting with {len(rows)} existing comments (target {TARGET}).")

    post_links = []
    for feed in SUB_FEEDS:
        print(f"Feed: {feed}")
        xml = fetch(feed)
        if not xml:
            continue
        try:
            root = ET.fromstring(xml)
            for e in root.findall("a:entry", NS):
                link = e.find("a:link", NS)
                if link is not None and link.attrib.get("href"):
                    post_links.append(link.attrib["href"])
        except ET.ParseError:
            print("  parse error, skipping feed")
        time.sleep(POLITE)

    # dedupe + drop AMA/meta threads
    post_links = list(dict.fromkeys(post_links))
    post_links = [p for p in post_links if not any(s in p.lower() for s in SKIP_POST)]
    print(f"{len(post_links)} posts to pull comments from (AMA/meta filtered out).")

    for i, link in enumerate(post_links):
        if len(rows) >= TARGET:
            break
        cu = link.rstrip("/") + ".rss"
        xml = fetch(cu)
        time.sleep(POLITE)
        if not xml:
            continue
        try:
            cr = ET.fromstring(xml)
        except ET.ParseError:
            continue
        added = 0
        for e in cr.findall("a:entry", NS):
            c = e.find("a:content", NS)
            if c is None:
                continue
            t = clean(c.text)
            if MIN_LEN <= len(t) <= MAX_LEN and t.lower() not in seen:
                seen.add(t.lower())
                rows.append(t)
                added += 1
        save(rows)   # incremental: never lose progress
        print(f"  post {i+1}/{len(post_links)}: +{added}  (total {len(rows)})")

    print(f"\nSaved {len(rows)} comments -> {OUT}")
    if len(rows) < 200:
        print("Below 200 — Reddit likely rate-limited you. Wait ~10 min and run again;")
        print("it appends to the same file. Or top up by copy-pasting comments into the CSV.")
    else:
        print("Next: python prelabel_groq.py  (then REVIEW every label by hand)")


if __name__ == "__main__":
    main()
