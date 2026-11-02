"""Bulk loader populating PostgreSQL with SciFact or FiQA using precomputed embeddings."""
import argparse
import asyncio
import json
import os
import sys
import numpy as np
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from service.app.config import settings
from service.app.models import Document


async def load_dataset(dataset_name="scifact", batch_size=500):
    cache_dir = os.path.join("datasets", "cache")
    emb_path = os.path.join(cache_dir, f"{dataset_name}_BAAI_bge-small-en-v1.5_corpus_emb.npy")
    ids_path = os.path.join(cache_dir, f"{dataset_name}_doc_ids.json")

    if not os.path.exists(emb_path) or not os.path.exists(ids_path):
        print(f"Error: Cache not found for {dataset_name}. Run run_eval.py first to generate embeddings.")
        return

    print(f"Loading cached embeddings from {emb_path}...")
    embeddings = np.load(emb_path)
    with open(ids_path, "r", encoding="utf-8") as f:
        doc_ids = json.load(f)

    # Load text content from BEIR
    from beir.datasets.data_loader import GenericDataLoader
    dataset_path = os.path.join("datasets", dataset_name)
    print(f"Loading document texts from {dataset_path}...")
    corpus, _, _ = GenericDataLoader(dataset_path).load(split="test")

    print(f"Connecting to database: {settings.database_url}...")
    engine = create_async_engine(settings.database_url)

    total = len(doc_ids)
    print(f"Ingesting {total} documents in batches of {batch_size}...")

    async with AsyncSession(engine) as session:
        for i in range(0, total, batch_size):
            batch_ids = doc_ids[i : i + batch_size]
            batch_embs = embeddings[i : i + batch_size]

            values = []
            for d_id, emb in zip(batch_ids, batch_embs):
                doc_obj = corpus.get(d_id, {})
                title = doc_obj.get("title", "")
                text = doc_obj.get("text", "")
                values.append({
                    "id": str(d_id),
                    "title": title,
                    "text": text,
                    "embedding": emb.tolist(),
                    "metadata_": {"source_dataset": dataset_name},
                })

            stmt = insert(Document).values(values)
            stmt = stmt.on_conflict_do_update(
                index_elements=["id"],
                set_={
                    "title": stmt.excluded.title,
                    "text": stmt.excluded.text,
                    "embedding": stmt.excluded.embedding,
                    "metadata": stmt.excluded.metadata,
                },
            )
            await session.execute(stmt)
            await session.commit()
            print(f"  Ingested {min(i + batch_size, total)} / {total} documents...")

    await engine.dispose()
    print(f"Successfully loaded {total} documents into PostgreSQL!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="scifact", choices=["scifact", "fiqa"])
    parser.add_argument("--batch_size", type=int, default=500)
    args = parser.parse_args()

    asyncio.run(load_dataset(args.dataset, args.batch_size))
