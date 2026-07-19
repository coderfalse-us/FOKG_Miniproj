"""Parsing utilities for the FoKG mini-project fact-checking datasets.

The input files (KG-2022-train.nt.txt / KG-2022-test.nt.txt) contain reified
RDF statements in N-Triples format. Each fact is described by:

    <fact-uri> rdf:type          rdf:Statement .
    <fact-uri> rdf:subject       <subject-uri> .
    <fact-uri> rdf:predicate     <predicate-uri> .
    <fact-uri> rdf:object        <object-uri> .
    <fact-uri> swc:hasTruthValue "0.0|1.0"^^xsd:float .   (train only)
"""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
TRUTH_PROP = "http://swc2017.aksw.org/hasTruthValue"

# <s> <p> <o> .  or  <s> <p> "literal"^^<datatype> .
TRIPLE_RE = re.compile(
    r'<([^>]+)>\s+<([^>]+)>\s+(?:<([^>]+)>|"([^"]*)"(?:\^\^<[^>]+>)?)\s*\.'
)


@dataclass
class Fact:
    """One reified statement: (subject, predicate, object) plus optional label."""
    fact_id: str
    subject: str = ""
    predicate: str = ""
    obj: str = ""
    truth: Optional[float] = None


def parse_facts(path: str) -> List[Fact]:
    """Parse an N-Triples file of reified statements into a list of Facts."""
    facts: Dict[str, Fact] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = TRIPLE_RE.match(line)
            if not m:
                continue
            s, p, o_uri, o_lit = m.groups()
            fact = facts.setdefault(s, Fact(fact_id=s))
            if p == RDF + "subject":
                fact.subject = o_uri
            elif p == RDF + "predicate":
                fact.predicate = o_uri
            elif p == RDF + "object":
                fact.obj = o_uri
            elif p == TRUTH_PROP:
                fact.truth = float(o_lit)
    return list(facts.values())


def write_result_file(facts: List[Fact], scores, path: str) -> None:
    """Write scores in the GERBIL result.ttl format required by the task."""
    with open(path, "w", encoding="utf-8") as f:
        for fact, score in zip(facts, scores):
            f.write(
                f"<{fact.fact_id}> <http://swc2017.aksw.org/hasTruthValue> "
                f'"{score:.4f}"^^<http://www.w3.org/2001/XMLSchema#double> .\n'
            )


if __name__ == "__main__":
    import sys
    from collections import Counter

    for name in ("KG-2022-train.nt.txt", "KG-2022-test.nt.txt"):
        facts = parse_facts(os.path.join(os.path.dirname(__file__), "data", name))
        labels = Counter(f.truth for f in facts)
        preds = Counter(f.predicate.rsplit("/", 1)[-1] for f in facts)
        missing = sum(1 for f in facts if not (f.subject and f.predicate and f.obj))
        print(f"{name}: {len(facts)} facts, labels={dict(labels)}, incomplete={missing}")
        print(f"  top predicates: {preds.most_common(12)}")
