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
3. The stored scores come from two models. One batch of the scored file (see
   headline_analyzer.OTHER_MODEL_SOURCE) does not reproduce with
   ProsusAI/finbert; it reproduces with yiyanghkust/finbert-tone, a different
   model that calls most news headlines neutral. Every other source
   reproduces with ProsusAI/finbert, whatever its date.

    python model_probe.py            # 1 and 2: score the fixed lists below
    python model_probe.py --stored   # also 3: rescore a sample of stored
                                     # headlines with both models (needs the
                                     # scored file and the second model;
                                     # about two minutes)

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

# For the stored scores: which model reproduces them, by source and by date?
OTHER_MODEL = "yiyanghkust/finbert-tone"
STORED_PER_GROUP = 300         # headlines per source and period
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
    """Which model produced the stored scores?

    Takes STORED_PER_GROUP short headlines from each of four parts of the
    scored file (the batch named in headline_analyzer.OTHER_MODEL_SOURCE and
    every other source, each dated before and from SCORER_CHANGE_DATE),
    rescores them with this project's model and with the other one, and counts
    how many stored scores each reproduces to within TOLERANCE. Then counts how
    far that batch reaches into the index, which keeps one row per headline
    and averages the scores of its copies."""
    import tempfile
    import duckdb
    from transformers import BertForSequenceClassification, BertTokenizer
    import headline_analyzer as ha

    change, batch, scored = str(ha.SCORER_CHANGE_DATE.date()), ha.OTHER_MODEL_SOURCE, ha.PARQUET_PATH
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{tempfile.mkdtemp(prefix='stark_probe_')}'")
    groups, parts = [], []
    try:
        for source, same in ((batch, "="), ("all other sources", "IS DISTINCT FROM")):
            for dated, side in (("before", "<"), ("from", ">=")):
                where = (f"source_file {same} $2 AND date >= '1990-01-01' "
                         f"AND date {side} CAST($3 AS TIMESTAMP)")
                rows, near_zero = con.execute(
                    f"""SELECT COUNT(*), AVG(CASE WHEN abs(sentiment_score) < 0.01 THEN 1.0 ELSE 0 END)
                        FROM read_parquet($1) WHERE {where}""", [scored, batch, change]).fetchone()
                # md5 gives a fixed, arbitrary order: the same sample on every run
                part = con.execute(
                    f"""SELECT ticker, headline, sentiment_score FROM read_parquet($1)
                        WHERE {where} AND length(headline) < {STORED_MAX_CHARS}
                        ORDER BY md5(ticker || headline), sentiment_score LIMIT {4 * STORED_PER_GROUP}""",
                    [scored, batch, change]).fetchdf()
                part = part.drop_duplicates(["ticker", "headline"]).head(STORED_PER_GROUP)
                groups.append({"source": source, "dated": dated, "rows": int(rows),
                               "share_within_0.01_of_zero": round(float(near_zero), 3)})
                parts.append(part.assign(group=len(groups) - 1))
        reach = con.execute(
            """
            WITH g AS (
                SELECT MIN(date) AS date, COUNT(*) AS copies,
                       SUM(CASE WHEN source_file = $2 THEN 1 ELSE 0 END) AS other_copies,
                       AVG(sentiment_score) AS score,
                       AVG(CASE WHEN source_file IS DISTINCT FROM $2 THEN sentiment_score END) AS score_this_model
                FROM read_parquet($1) GROUP BY ticker, hash(headline))
            SELECT date >= CAST($3 AS TIMESTAMP) AS late,
                   COUNT(*) AS n,
                   SUM(CASE WHEN other_copies = copies THEN 1 ELSE 0 END) AS only_other,
                   SUM(CASE WHEN other_copies > 0 AND other_copies < copies THEN 1 ELSE 0 END) AS averaged,
                   AVG(CASE WHEN other_copies > 0 AND other_copies < copies THEN abs(score - score_this_model) END),
                   AVG(CASE WHEN other_copies > 0 AND other_copies < copies
                            THEN CASE WHEN sign(score) <> sign(score_this_model) THEN 1.0 ELSE 0.0 END END)
            FROM g WHERE date >= '1990-01-01' GROUP BY 1
            """, [scored, batch, change]).fetchall()
    finally:
        con.close()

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

    for i, group in enumerate(groups):
        part = sample[sample["group"] == i]
        group["headlines"] = int(len(part))
        for name in ("this_model", "other_model"):
            close = (part[name] - part["sentiment_score"]).abs() < TOLERANCE
            group[name + "_reproduces"] = round(float(close.mean()), 3)

    by_date = {}
    for late, n, only_other, averaged, shift, flips in reach:
        by_date["from" if late else "before"] = {
            "rows": int(n), "other_model_only": int(only_other), "averaged_with_this_model": int(averaged),
            "share_with_other_model_score": round((only_other + averaged) / n, 3),
            "mean_shift_where_averaged": round(float(shift), 3),
            "share_changing_sign_where_averaged": round(float(flips), 3)}
    total = sum(v["rows"] for v in by_date.values())
    touched = sum(v["other_model_only"] + v["averaged_with_this_model"] for v in by_date.values())
    return {"this_model": "ProsusAI/finbert", "other_model": OTHER_MODEL, "other_model_source_file": batch,
            "change_date": change,
            "sample": {"headlines_per_group": STORED_PER_GROUP, "max_characters": STORED_MAX_CHARS,
                       "tolerance": TOLERANCE, "tickers": int(sample["ticker"].nunique())},
            "groups": groups,
            "other_model_rows": sum(g["rows"] for g in groups if g["source"] == batch),
            "index": {"rows": total, "with_other_model_score": touched,
                      "share_with_other_model_score": round(touched / total, 3), "by_date": by_date}}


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
        print(f"\n  stored scores, {st['sample']['headlines_per_group']} short headlines per group:")
        for g in st["groups"]:
            print(f"  {g['source']:26} dated {g['dated']:6} {st['change_date']} ({g['rows']:>10,} rows): "
                  f"{g['this_model_reproduces'] * 100:5.1f}% reproduce with {st['this_model']}, "
                  f"{g['other_model_reproduces'] * 100:5.1f}% with {st['other_model']}")
        ix = st["index"]
        print(f"  index rows with a score from the other model: {ix['with_other_model_score']:,} "
              f"({ix['share_with_other_model_score'] * 100:.1f}%)")
        for dated, r in ix["by_date"].items():
            print(f"    dated {dated:6} {st['change_date']}: {r['share_with_other_model_score'] * 100:.1f}% of "
                  f"{r['rows']:,} rows ({r['other_model_only']:,} that model only, "
                  f"{r['averaged_with_this_model']:,} averaged with this one)")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
