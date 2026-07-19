"""FoKG mini-project: fact-checking engine against DBpedia.

Pipeline
--------
1. Parse the reified train/test statements (data_utils).
2. For every fact, fetch all predicates connecting subject and object in
   DBpedia, in both directions (evidence, cached locally).
3. Turn the connecting predicates into boolean/count features.
4. Train a logistic regression on the labelled training facts; the honest
   generalisation score is estimated with 5-fold cross-validation.
5. Score the test facts and write GERBIL-compatible result files.

Usage:  python fact_checker.py
"""

import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from data_utils import parse_facts, write_result_file
from evidence import collect_evidence, evidence_for

DATA_DIR = os.environ.get("FOKG_DATA_DIR", os.path.join(os.path.dirname(__file__), "data"))
TRAIN_FILE = os.path.join(DATA_DIR, "KG-2022-train.nt.txt")
TEST_FILE = os.path.join(DATA_DIR, "KG-2022-test.nt.txt")

DBO = "http://dbpedia.org/ontology/"
DBP = "http://dbpedia.org/property/"
WIKILINK = DBO + "wikiPageWikiLink"

# The nine relation types appearing in the datasets (for one-hot features).
PREDICATES = [
    "award", "author", "birthPlace", "deathPlace", "foundationPlace",
    "spouse", "starring", "subsidiary", "team",
]


def features(fact, cache) -> list:
    """Convert the connecting predicates of one fact into a feature vector."""
    edges = evidence_for(fact, cache)
    name = fact.predicate.rsplit("/", 1)[-1]

    fwd = {e[2:] for e in edges if e.startswith("f|")}
    bwd = {e[2:] for e in edges if e.startswith("b|")}
    non_wiki = (fwd | bwd) - {WIKILINK}

    row = [
        1.0 if DBO + name in fwd else 0.0,          # exact dbo triple exists
        1.0 if DBP + name in fwd else 0.0,          # matching dbp (infobox) triple
        1.0 if DBO + name in bwd or DBP + name in bwd else 0.0,  # inverse match
        1.0 if WIKILINK in fwd else 0.0,            # subject links to object
        1.0 if WIKILINK in bwd else 0.0,            # object links to subject
        1.0 if non_wiki else 0.0,                   # any semantic edge at all
        float(min(len(non_wiki), 5)),               # how many semantic edges
    ]
    # one-hot of the claimed relation, so the model can learn per-relation bias
    row += [1.0 if name == p else 0.0 for p in PREDICATES]
    return row


def main() -> None:
    train = parse_facts(TRAIN_FILE)
    test = parse_facts(TEST_FILE)
    print(f"train: {len(train)} facts | test: {len(test)} facts")

    cache = collect_evidence(train + test)

    X_train = np.array([features(f, cache) for f in train])
    y_train = np.array([f.truth for f in train])
    X_test = np.array([features(f, cache) for f in test])

    model = LogisticRegression(max_iter=1000, C=1.0)

    # honest estimate: every training fact is scored by a model that never saw it
    cv_scores = cross_val_predict(
        model, X_train, y_train, cv=5, method="predict_proba"
    )[:, 1]
    print(f"5-fold CV ROC AUC on train: {roc_auc_score(y_train, cv_scores):.4f}")

    model.fit(X_train, y_train)
    train_scores = model.predict_proba(X_train)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]
    print(f"ROC AUC on train (fitted):   {roc_auc_score(y_train, train_scores):.4f}")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    write_result_file(train, train_scores, os.path.join(out_dir, "result_train.ttl"))
    write_result_file(test, test_scores, os.path.join(out_dir, "result.ttl"))
    print("wrote result_train.ttl (for the SW 2022 Train check) and result.ttl (test)")


if __name__ == "__main__":
    main()
