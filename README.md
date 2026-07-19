# Fact-Checking Engine — FoKG Mini-Project (SS 2026)

Fact-checking engine for the *Foundations of Knowledge Graphs* course at
Paderborn University. Given a set of RDF claims, the system checks each one
against DBpedia and outputs a veracity score between 0 (false) and 1 (true).

**5-fold cross-validated ROC AUC: 0.899** (pass threshold: 0.60).

## Approach

Each claim is a reified triple `(subject, predicate, object)`. For every claim
we query the public DBpedia SPARQL endpoint to find all edges connecting the
subject and object — in both directions. The intuition is simple: true claims
leave traces in DBpedia (exact triples, infobox properties, wikilinks), while
false claims pair entities that have nothing to do with each other.

The evidence is turned into a 16-dimensional feature vector per claim:

- Whether the exact `dbo:` or `dbp:` triple exists
- Whether the inverse triple exists
- Whether wikilinks connect the two entities (in either direction)
- Whether any semantic edge exists at all, and how many
- A one-hot encoding of the claimed relation type (9 relations)

A logistic regression classifier is trained on the 1,234 labelled training
claims. Its output probability is used directly as the veracity score.

## Repository layout

```
├── data/
│   ├── KG-2022-train.nt.txt    # labelled training claims
│   └── KG-2022-test.nt.txt     # unlabelled test claims
├── data_utils.py                # parse reified N-Triples, write result files
├── evidence.py                  # batched SPARQL queries + local caching
├── fact_checker.py              # features, model training, prediction (run this)
├── requirements.txt             # Python dependencies
├── result.ttl                   # veracity scores for the test set
└── result_train.ttl             # scores for the training set (sanity check)
```

## How to run

Requires Python ≥ 3.9 and an internet connection for the first run (to query
DBpedia). Subsequent runs use the local cache and work offline.

```bash
pip install -r requirements.txt
python fact_checker.py
```

Output:

```
train: 1234 facts | test: 1342 facts
2184 pairs to fetch (0 already cached)
  fetched 40/2184 pairs
  ...
5-fold CV ROC AUC on train: 0.8988
ROC AUC on train (fitted):   0.9086
wrote result_train.ttl (for the SW 2022 Train check) and result.ttl (test)
```

The first run takes a few minutes (55 batched requests with polite delays);
later runs finish in seconds.

## Evaluating on GERBIL

1. Go to http://gerbil-kbc.aksw.org/gerbil/config
2. Experiment type: **Fact Checking**
3. Enter your team name and email
4. Upload `result.ttl` (test scores) or `result_train.ttl` (train scores)
5. Dataset: **SW 2022 Test** for `result.ttl`, or **SW 2022 Train** for
   `result_train.ttl`
6. Agree to publish and the disclaimer, then submit

## How it works in detail

### Parsing (`data_utils.py`)

The input files use RDF reification — each claim is spread across five
N-Triples lines with a shared URI. The parser reassembles these into `Fact`
objects with fields for subject, predicate, object, and (for train data) the
truth label. The result writer outputs the required GERBIL format:
`<claim-id> <hasTruthValue> "score"^^xsd:double .`

### Evidence collection (`evidence.py`)

For each unique (subject, object) pair, we send a SPARQL query to
`https://dbpedia.org/sparql` asking for every predicate connecting the two
entities, in both directions:

```sparql
SELECT ?s ?o ?p ?dir WHERE {
  VALUES (?s ?o) { (<subject> <object>) ... }
  { ?s ?p ?o . BIND("f" AS ?dir) }
  UNION
  { ?o ?p ?s . BIND("b" AS ?dir) }
}
```

Queries are batched (40 pairs per request) to keep the number of HTTP calls
low. All responses are cached in `evidence_cache.json` so the endpoint is only
hit once per pair, even across runs. Retries with exponential backoff handle
the occasional timeout from the public endpoint.

### Feature extraction and classification (`fact_checker.py`)

Each claim's cached evidence is converted into 16 features:

| # | Feature | Description |
|---|---------|-------------|
| 1 | `dbo_match` | Exact `dbo:` triple exists (s → o) |
| 2 | `dbp_match` | Matching `dbp:` infobox triple exists |
| 3 | `inverse_match` | The triple exists in the reverse direction |
| 4 | `wikilink_fwd` | Subject's Wikipedia page links to object |
| 5 | `wikilink_bwd` | Object's Wikipedia page links to subject |
| 6 | `any_semantic` | Any non-wikilink edge connects them |
| 7 | `n_semantic` | Number of semantic edges (capped at 5) |
| 8–16 | `relation_*` | One-hot encoding of the 9 relation types |

A logistic regression model learns the weights. Cross-validation confirms the
model generalises (AUC 0.899), then the final model is trained on all labelled
data and used to score the test claims.

## Dependencies

- `requests` — HTTP calls to the DBpedia SPARQL endpoint
- `numpy` — numeric arrays
- `scikit-learn` — logistic regression and cross-validation
