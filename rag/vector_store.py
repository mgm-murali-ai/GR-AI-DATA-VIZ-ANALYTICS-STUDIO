import json, re, shutil, sqlite3
from datetime import datetime 
from pathlib import Path
import numpy as np 

ROOT = Path(__file__).resolve().parent.parent 
DB = ROOT / "data" / "processed" / "vector_store.db"
CORPUS = ROOT / "data" / "datasets"     # one folder per company

ALL = "All documents"
UPLOADS = "My uploads"


def get_companies():
    return sorted(p.name for p in CORPUS.iterdir() if p.is_dir()) if CORPUS.exists() else []

def initialize():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as C:
        C.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)
def replace_document(source, chunks, embedding):
    if len(chunks) != len(embedding):
        raise ValueError("Content and embedding lengths do not match.")
    initialize()
    with sqlite3.connect(DB) as C:
        C.execute("DELETE FROM chunks WHERE source = ?", (source,))
        C.executemany(
            "INSERT INTO chunks (source, content, embedding) VALUES (?, ?, ?)",
            [(source, t, json.dumps(np.asarray(v).tolist())) for t, v in zip(chunks, embedding)]
        )

def company_filter(company):
    """Company documents are stored as "<company> - <file>"; anything else is an upload."""
    if company == ALL:
        where, values = "", []
    elif company == UPLOADS:
        names = get_companies()
        where = " WHERE " + " AND ".join(["substr(source, 1, ?) <> ?"] * len(names)) if names else ""
        values = [x for name in names for x in (len(name) + 3, f"{name} - ")]
    else:       # compare the start of the name exactly ("_" is a wildcard in LIKE)
        where, values = " WHERE substr(source, 1, ?) = ?", [len(company) + 3, f"{company} - "]
    return where, values


def check_company_name(name):
    """Return the name to use for a company, or raise ValueError if it is not allowed."""
    name = " ".join(name.split())
    windows_names = {"con", "prn", "aux", "nul", *(f"{p}{n}" for p in ("com", "lpt") for n in range(1, 10))}
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,59}", name) or " - " in name:
        raise ValueError("Use up to 60 letters, numbers, spaces, - or _ (but not ' - ').")
    if name.lower() in {ALL.lower(), UPLOADS.lower(), *windows_names}:
        raise ValueError(f"'{name}' is reserved. Choose another name.")
    # "zx bank" means the existing "ZX Bank"
    return next((c for c in get_companies() if c.lower() == name.lower()), name)


def save_company_file(company, filename, data):
    """Keep a copy, so the company stays listed and can be loaded again."""
    folder = CORPUS / company / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / filename).write_bytes(data)


def delete_company(company):
    """Remove a company's chunks and move its folder to data/removed_datasets."""
    if company not in get_companies():
        raise ValueError(f"'{company}' is not a company in {CORPUS}")
    removed = ROOT / "data" / "removed_datasets"
    removed.mkdir(parents=True, exist_ok=True)
    target = removed / company
    if target.exists():     # removed once before: keep both copies
        target = removed / f"{company} {datetime.now():%Y%m%d-%H%M%S}"
    shutil.move(str(CORPUS / company), str(target))     # first: if this fails, nothing changes
    where, values = company_filter(company)
    initialize()
    with sqlite3.connect(DB) as c:
        c.execute("DELETE FROM chunks" + where, values)


def get_chunks(company=ALL):
    where, values = company_filter(company)
    initialize()
    with sqlite3.connect(DB) as C:
        rows = C.execute("SELECT id, source, content, embedding FROM chunks" + where, values).fetchall()
    return [{
            "id": r[0],
            "source": r[1],
            "content": r[2],
            "embedding": np.asarray(json.loads(r[3]), dtype=np.float32)} for r in rows]
        
def get_sources(company=ALL):
    where, values = company_filter(company)
    initialize()
    with sqlite3.connect(DB) as c:
        query = "SELECT DISTINCT source FROM chunks" + where + " ORDER BY source"
        return [r[0] for r in c.execute(query, values)]

def remove_source(source):
    initialize()
    with sqlite3.connect(DB) as c:
        c.execute("DELETE FROM chunks WHERE source=?", (source,))
    # also drop the app's copy of an uploaded company file, or it would be loaded again
    company, found, filename = source.partition(" - ")
    if found and company in get_companies():
        (CORPUS / company / "uploads" / filename).unlink(missing_ok=True)