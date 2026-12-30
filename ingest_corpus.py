"""Load the company documents in data/datasets into the Naive RAG vector store.

Run from this folder:  python ingest_corpus.py
"""
from pathlib import Path

from rag.pipeline import ingest
from rag.vector_store import CORPUS     # data/datasets

COMPANY = "*"      # "*" loads every company, or give one folder name

# md/: the sample companies; uploads/: files added in the app
files = sorted([*CORPUS.glob(f"{COMPANY}/md/*.md"), *CORPUS.glob(f"{COMPANY}/uploads/*")])
if not files:
    raise SystemExit(f"No files found for '{COMPANY}' in {CORPUS}")

total = 0
for number, path in enumerate(files, 1):
    # the company name keeps files with the same name apart;
    # .txt lets the app read the Markdown as plain text
    company = path.parts[-3]
    name = f"{company} - {path.stem}.txt" if path.parts[-2] == "md" else f"{company} - {path.name}"
    try:
        chunks = ingest(name, path.read_bytes())
        total += chunks
        print(f"{number}/{len(files)} {name}: {chunks} chunks")
    except Exception as error:
        print(f"{number}/{len(files)} {name}: FAILED - {error}")

print(f"Done: {total} chunks from {len(files)} files")
