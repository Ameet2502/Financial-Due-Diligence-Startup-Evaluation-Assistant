"""Filesystem-backed store for parent chunks (Parent-Document Retrieval).

Only child chunks are embedded and indexed in Qdrant; parents are looked up
by id from here at query time and substituted in as the actual generation
context. A small addition to the Step 1 scaffold (not in the original
folder listing) because the pattern needs somewhere durable to live -
mirrors `data/parent_store/` already reserved for it.
"""

import json
import logging
import os

from app.models.domain import ContentType, ParentChunk

logger = logging.getLogger(__name__)


class ParentDocumentStore:
    """One JSON file per parent chunk, keyed by `parent_id`. Simple and
    inspectable rather than a database - due-diligence corpora for a single
    deal are small enough (dozens of documents, not millions) that this
    scales comfortably and needs no extra moving parts in docker-compose.
    """

    def __init__(self, storage_dir: str) -> None:
        self._storage_dir = storage_dir
        os.makedirs(self._storage_dir, exist_ok=True)

    def _path_for(self, parent_id: str) -> str:
        return os.path.join(self._storage_dir, f"{parent_id}.json")

    def save(self, parent: ParentChunk) -> None:
        with open(self._path_for(parent.parent_id), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "parent_id": parent.parent_id,
                    "source": parent.source,
                    "page_number": parent.page_number,
                    "text": parent.text,
                    "content_type": parent.content_type.value,
                },
                fh,
            )

    def save_many(self, parents: list[ParentChunk]) -> None:
        for parent in parents:
            self.save(parent)
        logger.info("Persisted %d parent chunks to %s", len(parents), self._storage_dir)

    def get(self, parent_id: str) -> ParentChunk | None:
        path = self._path_for(parent_id)
        if not os.path.exists(path):
            logger.warning("Parent chunk %s not found in %s", parent_id, self._storage_dir)
            return None
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return ParentChunk(
            parent_id=data["parent_id"],
            source=data["source"],
            page_number=data["page_number"],
            text=data["text"],
            content_type=ContentType(data["content_type"]),
        )
