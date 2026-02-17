from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    import chromadb

    chroma_url = os.getenv("CHROMA_URL", "http://localhost:8000")
    collection_name = "soccer_data"
    
    print("=" * 60)
    print("CLEAR VECTOR STORE")
    print("=" * 60)
    print()
    print(f"ChromaDB URL: {chroma_url}")
    print(f"Collection:   {collection_name}")
    print()

    try:
        chroma_client = chromadb.HttpClient(
            host=chroma_url.split("://")[-1].split(":")[0],
            port=int(chroma_url.rsplit(":", 1)[-1]),
        )
    except Exception as e:
        print(f"Error: Could not connect to ChromaDB at {chroma_url}")
        print(f"       {e}")
        print()
        print("Make sure ChromaDB is running:")
        print("  chroma run --path ./chroma_data")
        sys.exit(1)

    # Check if collection exists
    try:
        collection = chroma_client.get_collection(collection_name)
        doc_count = collection.count()
        print(f"Found {doc_count} documents in collection.")
    except Exception:
        print(f"Collection '{collection_name}' does not exist. Nothing to clear.")
        sys.exit(0)

    print()
    response = input("Are you sure you want to delete all documents? [y/N] ")
    if response.lower() not in ("y", "yes"):
        print("Aborted.")
        sys.exit(0)

    # Delete the collection
    print()
    print("Deleting collection...")
    chroma_client.delete_collection(collection_name)
    print(f"Collection '{collection_name}' deleted.")
    print()
    print("To re-ingest data, run:")
    print("  python3 ingest_data.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
