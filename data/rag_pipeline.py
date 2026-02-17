import csv
import json
import logging
import uuid
from typing import Any, Callable, Literal

from data.models import DocumentMetadata, SoccerDocument

logger = logging.getLogger(__name__)

# Default chunking parameters
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


class RAGPipeline:

    def __init__(
        self,
        collection: Any,
        embedding_fn: Callable[[list[str]], list[list[float]]],
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        self.collection = collection
        self.embedding_fn = embedding_fn
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest(
        self,
        file_path: str,
        file_type: Literal["csv", "json"],
        metadata: DocumentMetadata,
    ) -> int:
        texts = self._parse_file(file_path, file_type)
        if not texts:
            logger.warning("No content extracted from %s — skipping.", file_path)
            return 0

        chunks = self._chunk_documents(texts, metadata)
        if not chunks:
            return 0

        contents = [doc.content for doc in chunks]
        embeddings = self.embedding_fn(contents)

        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {
                "source": doc.metadata.source,
                "date_range": doc.metadata.date_range,
                "competition": doc.metadata.competition,
                "data_type": doc.metadata.data_type,
            }
            for doc in chunks
        ]

        self.collection.add(
            ids=ids,
            documents=contents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        logger.info("Stored %d chunks from %s", len(chunks), file_path)
        return len(chunks)

    def _parse_file(
        self, file_path: str, file_type: Literal["csv", "json"]
    ) -> list[str]:
        if file_type == "csv":
            return self._parse_csv(file_path)
        elif file_type == "json":
            return self._parse_json(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

    @staticmethod
    def _parse_csv(file_path: str) -> list[str]:
        texts: list[str] = []
        with open(file_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                line = ", ".join(f"{k}: {v}" for k, v in row.items() if v)
                if line.strip():
                    texts.append(line)
        return texts

    @staticmethod
    def _parse_json(file_path: str) -> list[str]:
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            entries = data
        else:
            entries = [data]

        texts: list[str] = []
        for entry in entries:
            if isinstance(entry, dict):
                line = ", ".join(f"{k}: {v}" for k, v in entry.items() if v)
            else:
                line = str(entry)
            if line.strip():
                texts.append(line)
        return texts

    def _chunk_documents(
        self, texts: list[str], metadata: DocumentMetadata
    ) -> list[SoccerDocument]:
        chunks: list[SoccerDocument] = []
        for text in texts:
            if len(text) <= self.chunk_size:
                chunks.append(SoccerDocument(content=text, metadata=metadata))
            else:
                start = 0
                while start < len(text):
                    end = start + self.chunk_size
                    chunk_text = text[start:end]
                    if chunk_text.strip():
                        chunks.append(
                            SoccerDocument(content=chunk_text, metadata=metadata)
                        )
                    start += self.chunk_size - self.chunk_overlap
        return chunks
