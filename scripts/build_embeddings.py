"""Create the meaning-based ("semantic") search index for the knowledge base.

Run it after build_kb.py / fetch_reddit.py (build_knowledge_base.bat does this for you):

    python scripts/build_embeddings.py

It sends every knowledge-base chunk to Gemini's embedding model once and saves the vectors
in data/kb/embeddings.npz. Re-running it only embeds chunks that are new or changed, so a
refresh is cheap. Embedding is billed per token like other Gemini calls; check Google's
current pricing page before embedding a very large knowledge base.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import embeddings  # noqa: E402
from src.model import _load_env  # noqa: E402,F401  (reads .env)
from src.store import kb_directory, load_chunks  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=100, help="chunks per API request (max 100)")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between requests")
    args = ap.parse_args(argv)

    folder = kb_directory()
    if folder is None:
        folder = ROOT / "data" / "kb"
        folder.mkdir(parents=True, exist_ok=True)
    if not embeddings.api_key():
        print("No LLM_API_KEY in .env, so semantic search can't be built. Keyword search still works.")
        return 1
    chunks = load_chunks()
    path = folder / embeddings.FILENAME
    old_vectors: dict[str, np.ndarray] = {}
    if path.is_file():
        data = np.load(path, allow_pickle=False)
        old_vectors = {f"{cid}|{fp}": vec for cid, fp, vec in zip(data["ids"], data["fingerprints"], data["vectors"])}

    ids, fps, vectors, todo = [], [], [], []
    for chunk in chunks:
        cid, fp = str(chunk["chunk_id"]), embeddings.chunk_fingerprint(chunk)
        ids.append(cid)
        fps.append(fp)
        vectors.append(old_vectors.get(f"{cid}|{fp}"))
        if vectors[-1] is None:
            todo.append(len(ids) - 1)
    print(f"{len(chunks)} chunks; {len(chunks) - len(todo)} already embedded, {len(todo)} to embed "
          f"with {embeddings.embed_model()}.")

    batch = max(1, min(100, args.batch))
    for start in range(0, len(todo), batch):
        rows = todo[start:start + batch]
        texts = [chunks[i]["text"] for i in rows]
        titles = [str(chunks[i].get("title", "")) for i in rows]
        for attempt in range(5):
            try:
                result = embeddings.embed_texts(texts, kind="document", titles=titles)
                break
            except Exception as exc:  # rate limits: back off and retry
                wait = 10 * (attempt + 1)
                print(f"  request failed ({exc}); retrying in {wait}s")
                time.sleep(wait)
        else:
            print("Giving up for now. Run this script again later; finished chunks are kept.")
            break
        for i, vec in zip(rows, result):
            vectors[i] = np.asarray(vec, dtype="float16")
        done = min(start + batch, len(todo))
        if done % 1000 < batch or done == len(todo):
            print(f"  [{done}/{len(todo)}]")
        time.sleep(args.delay)

    keep = [i for i, v in enumerate(vectors) if v is not None]
    if not keep:
        print("Nothing embedded.")
        return 1
    tmp = path.with_name("embeddings.tmp.npz")
    np.savez_compressed(tmp, ids=np.array([ids[i] for i in keep]), fingerprints=np.array([fps[i] for i in keep]),
                        vectors=np.stack([vectors[i] for i in keep]).astype("float16"))
    tmp.replace(path)
    print(f"Done. Saved {len(keep)} vectors to {path}. Restart the app to use semantic search.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
