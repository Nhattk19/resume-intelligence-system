"""Persistent Qdrant index and corresponding immutable source pages."""

from contextlib import closing
from pathlib import Path
from uuid import uuid4

from qdrant_client import QdrantClient, models

from .chunker import chunks
from .embedding import Embedding
from .models import MODELS, ROOT
from .section_chunker import section_chunks
from .sources import (
    digest,
    documents,
    export_signature,
    fingerprint,
    has_raw,
    raw_signature,
    read_json,
    write_json,
)


def index_settings(rag):
    strategy = rag.get("chunk_strategy", "token")
    if strategy not in ("token", "section"):
        raise ValueError(f"Unknown chunk strategy: {strategy}")
    return {
        "version": 1,
        **({"chunk_strategy": strategy} if strategy != "token" else {}),
        "chunk_size": rag["chunk_size"],
        "overlap": rag["overlap"],
        "model": MODELS["embedding"][0],
        "revision": MODELS["embedding"][1],
    }


def index_signature(source, rag):
    files = ("chunker.py", "section_chunker.py", "embedding.py", "vector_store.py")
    return fingerprint(
        [
            source,
            index_settings(rag),
            [digest(Path(__file__).with_name(f)) for f in files],
        ]
    )


def build(folder, config):
    source = (
        raw_signature(folder, config) if has_raw(folder) else export_signature(folder)
    )
    build_documents(documents(folder, config), config, source=source)


def build_documents(records, config, *, source=None):
    rag = config["rag"]
    settings = index_settings(rag)
    split = section_chunks if settings.get("chunk_strategy") == "section" else chunks
    path = ROOT / rag["index_dir"]
    encoder = Embedding(config["cpu_threads"], config.get("device", "auto"))
    catalog = {}
    passages = []
    for doc, record in records:
        parts = list(split(doc, encoder.tokenizer, rag["chunk_size"], rag["overlap"]))
        if not parts:
            raise ValueError(f"No indexable text for {doc['resume_id']}")
        passages.extend(parts)
        catalog[doc["resume_id"]] = {
            "name": record["name"],
            "ie": record,
            "methods": [
                page["extraction_method"]
                for page in doc["pages"]
                if "extraction_method" in page
            ],
            "source_file": doc["pages"][0]["source_file"],
            "pages": [page["text"] for page in doc["pages"]],
        }
    if not catalog:
        raise ValueError("Empty corpus")
    name = "resumes_" + uuid4().hex
    path.mkdir(exist_ok=True, parents=True)
    with closing(QdrantClient(path=str(path / "qdrant"))) as client:
        client.create_collection(
            name,
            vectors_config=models.VectorParams(
                size=1024, distance=models.Distance.COSINE
            ),
        )
        for start in range(0, len(passages), 32):
            batch = passages[start : start + 32]
            vectors = encoder.encode([p["text"] for p in batch])
            client.upsert(
                name,
                points=[
                    models.PointStruct(id=i, vector=v.tolist(), payload=p)
                    for i, (p, v) in enumerate(zip(batch, vectors, strict=True), start)
                ],
            )
            print(f"Indexed {start + len(batch)}/{len(passages)} chunks", flush=True)
        # Switch only after all vectors have been persisted.
        manifest = path / "catalog.json"
        previous = read_json(manifest)["collection"] if manifest.exists() else None
        write_json(
            manifest,
            {
                "collection": name,
                "resumes": catalog,
                "settings": settings,
                "chunk_count": len(passages),
                "signature": index_signature(source, rag) if source else None,
                "resumes_sha256": fingerprint(catalog),
            },
        )
        if (
            previous
            and previous.startswith("resumes_")
            and client.collection_exists(previous)
        ):
            client.delete_collection(previous)
    print(f"{len(catalog)} resumes in {path}")
    return passages, encoder.tokenizer


class Store:
    def __init__(self, rag):
        path = ROOT / rag["index_dir"]
        if not (path / "catalog.json").is_file():
            raise ValueError("Missing index. Run run.py index --input <dir> first.")
        self.client = QdrantClient(path=str(path / "qdrant"))
        try:
            data = read_json(path / "catalog.json")
            self.name = data["collection"]
            self.catalog = data["resumes"]
            if (
                data.get("settings") != index_settings(rag)
                or not self.client.collection_exists(self.name)
                or self.client.count(self.name, exact=True).count != data["chunk_count"]
            ):
                raise ValueError(
                    "Missing or incompatible collection. Rebuild the index."
                )
        except Exception:
            self.close()
            raise

    def close(self):
        self.client.close()

    def search(self, vector, key, limit):
        condition = models.FieldCondition(
            key="resume_id", match=models.MatchValue(value=key)
        )
        results = self.client.query_points(
            self.name,
            query=vector.tolist(),
            query_filter=models.Filter(must=[condition]),
            limit=limit,
            with_payload=True,
        )
        return [point.payload for point in results.points]
