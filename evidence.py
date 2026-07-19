"""Evidence collection from the public DBpedia SPARQL endpoint.

For every fact (subject, predicate, object) we retrieve the set of predicates
that connect subject and object in DBpedia, in both directions. The connecting
predicates are the raw evidence from which features are derived later.

Queries are batched (many subject/object pairs per request) and all responses
are cached in a local JSON file, so the endpoint is only contacted once per
pair even across repeated runs.
"""

import json
import os
import time
from typing import Dict, List, Tuple

import requests

ENDPOINT = "https://dbpedia.org/sparql"
CACHE_FILE = os.path.join(os.path.dirname(__file__), "evidence_cache.json")
CHUNK_SIZE = 40
MAX_RETRIES = 5


def _sparql(query: str) -> list:
    """Run a SPARQL query with retries and return the result bindings."""
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(
                ENDPOINT,
                data={"query": query, "format": "application/sparql-results+json"},
                timeout=120,
            )
            if r.status_code == 200:
                return r.json()["results"]["bindings"]
            # 429/5xx: back off and retry
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("SPARQL endpoint kept failing for query:\n" + query[:500])


def _pair_key(s: str, o: str) -> str:
    return s + " " + o


def _load_cache() -> Dict[str, List[str]]:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache: Dict[str, List[str]]) -> None:
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f)


def _connection_query(pairs: List[Tuple[str, str]]) -> str:
    """Build one query returning every predicate linking each (s, o) pair.

    Forward links are tagged direction "f", backward links "b" so the caller
    can distinguish s->o from o->s edges.
    """
    values = "\n".join(f"(<{s}> <{o}>)" for s, o in pairs)
    return f"""
    SELECT ?s ?o ?p ?dir WHERE {{
      VALUES (?s ?o) {{ {values} }}
      {{ ?s ?p ?o . BIND("f" AS ?dir) }}
      UNION
      {{ ?o ?p ?s . BIND("b" AS ?dir) }}
    }}
    """


def collect_evidence(facts, verbose: bool = True) -> Dict[str, List[str]]:
    """Return {"<s> <o>": ["f|<pred>", "b|<pred>", ...]} for all facts.

    Each list entry is a connecting predicate prefixed with its direction.
    An empty list means DBpedia contains no edge between the two entities.
    """
    cache = _load_cache()
    todo = []
    seen = set()
    for fact in facts:
        key = _pair_key(fact.subject, fact.obj)
        if key not in cache and key not in seen:
            todo.append((fact.subject, fact.obj))
            seen.add(key)

    if verbose:
        print(f"{len(todo)} pairs to fetch ({len(cache)} already cached)")

    for i in range(0, len(todo), CHUNK_SIZE):
        chunk = todo[i : i + CHUNK_SIZE]
        bindings = _sparql(_connection_query(chunk))
        # default: no connection
        for s, o in chunk:
            cache.setdefault(_pair_key(s, o), [])
        for b in bindings:
            key = _pair_key(b["s"]["value"], b["o"]["value"])
            entry = b["dir"]["value"] + "|" + b["p"]["value"]
            if entry not in cache[key]:
                cache[key].append(entry)
        _save_cache(cache)
        if verbose:
            done = min(i + CHUNK_SIZE, len(todo))
            print(f"  fetched {done}/{len(todo)} pairs")
        time.sleep(0.5)  # be polite to the public endpoint

    return cache


def evidence_for(fact, cache: Dict[str, List[str]]) -> List[str]:
    """Look up the cached connecting predicates for one fact."""
    return cache.get(_pair_key(fact.subject, fact.obj), [])
