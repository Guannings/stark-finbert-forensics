#!/usr/bin/env python3
"""
Three known weaknesses of the models and scores this project relies on, measured.

1. The sentiment model (ProsusAI/finbert) reads strong verbs literally.
   "Apple tops quarterly estimates" scores clearly positive; "Apple crushes
   quarterly estimates", which says the same thing more loudly, scores clearly
   negative.
2. The search model (BAAI/bge-base-en-v1.5) matches topic, not direction.
   For "Apple tops forecasts" it ranks "Apple falls short of forecasts" above
   a genuine paraphrase.
3. The stored scores come from two models. Headlines dated before April 2023
   reproduce with ProsusAI/finbert; those dated from April 2023 on do not, and
   reproduce instead with yiyanghkust/finbert-tone, a different model that
   calls most news headlines neutral.

    python model_probe.py            # 1 and 2: score the fixed lists below
    python model_probe.py --stored   # also 3: rescore a sample of stored
                                     # headlines with both models (needs the
                                     # headline data and the second model)

Writes results/model_probe.json. The README's tables are that file.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(SCRIPT_DIR, "results", "model_probe.json")

# (group, headline). Within a group the headlines mean the same thing for the stock.
HEADLINES = [
    ("good news, plain verb", "Apple tops quarterly estimates"),
    ("good news, plain verb", "Apple exceeds quarterly estimates"),
    ("good news, plain verb", "Apple beats quarterly earnings estimates"),
    ("good news, plain verb", "Apple reports record quarterly revenue"),
    ("good news, strong verb", "Apple crushes quarterly estimates"),
    ("good news, strong verb", "Apple smashes quarterly estimates"),
    ("good news, strong verb", "Apple destroys quarterly estimates"),
    ("good news, strong verb", "Apple blows past quarterly estimates"),
    ("good news, strong verb", "Apple shares skyrocket after earnings"),
    ("good news, strong verb", "Nvidia crushes expectations as AI demand surges"),
    ("good news, read as neutral", "Apple raises full-year guidance"),
    ("good news, read as neutral", "Apple shares soar after earnings"),
    ("bad news", "Apple misses quarterly estimates"),
    ("bad news", "Apple falls short of quarterly estimates"),
    ("bad news", "Apple cuts full-year guidance"),
]

# For the search model: one query, paraphrases and opposites.
SIMILARITY_QUERY = "Apple tops forecasts"
SIMILARITY_OTHERS = [
    ("same meaning", "Apple beats estimates"),
    ("same meaning", "iPhone sales help Apple beat estimates"),
    ("opposite meaning", "Apple falls short of forecasts"),
    ("opposite meaning", "Apple misses forecasts"),
]

# For the stored scores: which model reproduces them, before and after the change date?
OTHER_MODEL = "yiyanghkust/finbert-tone"
STORED_TICKERS = ("NVDA", "AAPL", "JPM", "BA")
STORED_PER_GROUP = 60          # headlines per ticker and period
STORED_MAX_CHARS = 160         # real headlines only, not article text
TOLERANCE = 0.02


def score_headlines() -> list[dict]:
    from headline_analyzer import score_headline_live
    rows = []
    for group, headline in HEADLINES:
        score = score_headline_live(headline)
        if score is None:
            raise RuntimeError("FinBERT is not available (model not downloaded, or torch missing)")
        rows.append({"group": group, "headline": headline, "score": round(score, 3)})
    return rows


def similarities() -> dict:
    import semantic_search
    model = semantic_search.get_embedder()
    texts = [SIMILARITY_QUERY] + [h for _, h in SIMILARITY_OTHERS]
    emb = model.encode(texts, normalize_embeddings=True)
    return {"query": SIMILARITY_QUERY, "floor": semantic_search.MIN_SIMILARITY,
            "rows": [{"group": g, "headline": h, "similarity": round(float(sim), 2)}
                     for (g, h), sim in zip(SIMILARITY_OTHERS, emb[1:] @ emb[0])]}


def _batch_scores(tokenizer, model, device, texts, positive: int, negative: int) -> np.ndarray:
    """P(positive) - P(negative) for each text, in batches."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tokenizer(texts[i:i + 32], return_tensors="pt", padding=True,
                            truncation=True, max_length=64).to(device)
            probs = torch.softmax(model(**enc).logits, dim=-1)
            out.extend((probs[:, positive] - probs[:, negative]).cpu().tolist())
    return np.array(out)


def stored_score_check() -> dict:
    """Rescore a sample of stored headlines with this project's model and with
    the other one, on each side of the change date, and count how many stored
    scores each reproduces to within TOLERANCE."""
    import duckdb
    from transformers import BertForSequenceClassification, BertTokenizer
    import headline_analyzer as ha
    import semantic_search

    change = ha.SCORER_CHANGE_DATE
    rng = np.random.default_rng(0)
    parts = []
    for ticker in STORED_TICKERS:
        rows = semantic_search._load_ticker_rows(ticker)
        rows["date"] = pd.to_datetime(rows["date"])
        rows = rows[rows["headline"].str.len() < STORED_MAX_CHARS]
        for period, part in (("before", rows[rows["date"] < change]), ("after", rows[rows["date"] >= change])):
            take = rng.choice(len(part), size=min(STORED_PER_GROUP, len(part)), replace=False)
            parts.append(part.iloc[take].assign(period=period))
    sample = pd.concat(parts, ignore_index=True)
    texts = sample["headline"].astype(str).tolist()

    tokenizer, model, device = ha.get_finbert()                     # label order: positive, negative, neutral
    sample["this_model"] = _batch_scores(tokenizer, model, device, texts, positive=0, negative=1)

    other_tokenizer = BertTokenizer.from_pretrained(OTHER_MODEL)
    other = BertForSequenceClassification.from_pretrained(OTHER_MODEL, use_safetensors=False).eval()
    labels = {i: name.lower() for i, name in other.config.id2label.items()}
    positive = next(i for i, name in labels.items() if name.startswith("pos"))
    negative = next(i for i, name in labels.items() if name.startswith("neg"))
    sample["other_model"] = _batch_scores(other_tokenizer, other, "cpu", texts, positive, negative)

    out = {"change_date": str(change.date()), "this_model": "ProsusAI/finbert", "other_model": OTHER_MODEL,
           "sample": {"tickers": list(STORED_TICKERS), "headlines_per_ticker_and_period": STORED_PER_GROUP,
                      "max_characters": STORED_MAX_CHARS, "tolerance": TOLERANCE}}
    for period, part in sample.groupby("period"):
        out[period] = {"headlines": int(len(part))}
        for name in ("this_model", "other_model"):
            close = (part[name] - part["sentiment_score"]).abs() < TOLERANCE
            out[period][name + "_reproduces"] = round(float(close.mean()), 3)

    # how much of the index is on each side, and what the scores look like there
    con = duckdb.connect()
    try:
        counts = con.execute(
            """
            SELECT ticker = 'MARKET' AS market, date >= CAST($2 AS TIMESTAMP) AS late, COUNT(*),
                   AVG(CASE WHEN abs(sentiment_score) < 0.01 THEN 1.0 ELSE 0 END)
            FROM read_parquet($1) WHERE date >= '1990-01-01' GROUP BY 1, 2
            """, [ha.INDEX_PATH, str(change.date())]).fetchall()
    finally:
        con.close()
    rows = {(bool(m), bool(l)): (int(n), float(z)) for m, l, n, z in counts}
    total = sum(n for n, _ in rows.values())
    late = rows[(False, True)][0] + rows[(True, True)][0]
    out["index_rows_from_change_date"] = {"ticker_tagged": rows[(False, True)][0], "market_bucket": rows[(True, True)][0],
                                          "all": late, "share_of_index": round(late / total, 3)}
    out["share_of_ticker_tagged_scores_within_0.01_of_zero"] = {
        "before": round(rows[(False, False)][1], 3), "after": round(rows[(False, True)][1], 3)}
    return out


def main():
    parser = argparse.ArgumentParser(description="Measure two known weaknesses of the models")
    parser.add_argument("--stored", action="store_true",
                        help="also check which model produced the stored scores (needs the data)")
    args = parser.parse_args()

    result = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as fh:
            result = json.load(fh)

    result["model"] = "ProsusAI/finbert"
    result["score"] = "P(positive) - P(negative)"
    result["headlines"] = score_headlines()
    for row in result["headlines"]:
        print(f"  {row['score']:+.3f}  {row['headline']}   [{row['group']}]")

    result["search_model"] = "BAAI/bge-base-en-v1.5"
    result["similarity"] = similarities()
    print(f"\n  similarity to \"{SIMILARITY_QUERY}\":")
    for row in result["similarity"]["rows"]:
        print(f"  {row['similarity']:.2f}  {row['headline']}   [{row['group']}]")

    result.pop("corpus", None)          # an earlier version's count, withdrawn: it mostly matched article text
    if args.stored:
        result["stored_scores"] = stored_score_check()
        st = result["stored_scores"]
        for period, label in (("before", "dated before"), ("after", "dated from")):
            r = st[period]
            print(f"  stored scores {label} {st['change_date']} ({r['headlines']} sampled): "
                  f"{r['this_model_reproduces'] * 100:.1f}% reproduce with {st['this_model']}, "
                  f"{r['other_model_reproduces'] * 100:.1f}% with {st['other_model']}")
        rows = st["index_rows_from_change_date"]
        print(f"  index rows dated from the change date: {rows['all']:,} ({rows['share_of_index'] * 100:.1f}% of the index)")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
