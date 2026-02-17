from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DATASETS = [
    {
        "file": "data/datasets/world_cup_history.json",
        "type": "json",
        "source": "world-cup-history",
        "date_range": "2006-2022",
        "competition": "FIFA World Cup",
        "data_type": "match_narrative",
    },
    {
        "file": "data/datasets/premier_league_records.csv",
        "type": "csv",
        "source": "premier-league-records",
        "date_range": "1992-2022",
        "competition": "Premier League",
        "data_type": "statistical_records",
    },
    {
        "file": "data/datasets/club_histories.json",
        "type": "json",
        "source": "club-histories",
        "date_range": "1878-2024",
        "competition": "Multiple",
        "data_type": "club_history",
    },
]


def main() -> None:
    import chromadb
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    from data.models import DocumentMetadata
    from data.rag_pipeline import RAGPipeline

    chroma_url = os.getenv("CHROMA_URL", "http://localhost:8000")
    chroma_client = chromadb.HttpClient(host=chroma_url.split("://")[-1].split(":")[0],
                                         port=int(chroma_url.rsplit(":", 1)[-1]))
    embedding_fn = DefaultEmbeddingFunction()
    collection = chroma_client.get_or_create_collection(
        name="soccer_data",
        embedding_function=embedding_fn,
    )

    def embed(texts: list[str]) -> list[list[float]]:
        return embedding_fn(texts)

    pipeline = RAGPipeline(collection, embed)

    total = 0
    for ds in DATASETS:
        if not os.path.exists(ds["file"]):
            logger.warning("File not found: %s — skipping.", ds["file"])
            continue

        metadata = DocumentMetadata(
            source=ds["source"],
            date_range=ds["date_range"],
            competition=ds["competition"],
            data_type=ds["data_type"],
        )
        count = pipeline.ingest(ds["file"], ds["type"], metadata)
        total += count

    logger.info("Ingestion complete. Total chunks stored: %d", total)
    logger.info("Collection now has %d documents.", collection.count())


if __name__ == "__main__":
    main()
