"""Hybrid search: combine vector similarity with keyword overlap."""
import math
import re
import numpy as np
from rag.embedding_generator import generate_embeddings
from rag.vector_store import ALL, get_chunks


def cosine(a,b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a,b) / d) if d != 0 else 0.0

# filler words say nothing about which passage holds the answer
STOP = set("a an and are as at be by did do does for from had has have how in is it its many much "
           "of on or s that the their there this to was we were what when where which who whom why with".split())

def words(text):
    return set(re.findall(r"\b\w+\b", text.lower()))

def subject(source):
    """"Microsoft" for "<company> - Microsoft - <file>"; other sources have no subject."""
    parts = source.split(" - ")
    return parts[1].lower() if len(parts) >= 3 else ""

def hybrid_search(query, top_k=12, company=ALL):
    docs = get_chunks(company)  # only the chosen company's chunks
    if not docs:
        return []
    # a question that names a document's subject searches only that subject
    named = {n for n in {subject(d['source']) for d in docs}
             if n and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", query.lower())}
    if named:
        docs = [d for d in docs if subject(d['source']) in named]
    q = words(query) - STOP - words(" ".join(named))
    found = [q & words(d['content']) for d in docs]
    # a word found in few chunks counts for more than a common one
    weight = {w: math.log(1 + (len(docs) + 0.5) / (sum(w in f for f in found) + 0.5)) for w in q}
    total = sum(weight.values()) or 1
    qv = generate_embeddings([query])[0]
    results = []
    for d, f in zip(docs, found):
        s = cosine(qv, d['embedding'])
        k = sum(weight[w] for w in f) / total
        results.append({**{x:d[x] for x in ['source','content']},
                        'semantic_score': s,'keyword_score': k,
                        'score': 0.7*s + 0.3*k})
    return sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]
