import os
import chromadb

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.schema import Document
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from config import PROCESSED_DATA_DIR, VECTOR_STORE_DIR, EMBED_MODEL_NAME

# Embedding model
embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)

# Hierarchical parser: parent=2048 tokens, child=512 tokens
parser = HierarchicalNodeParser.from_defaults(
    chunk_sizes=[2048, 512]
)

DOCSTORE_PATH = os.path.join(VECTOR_STORE_DIR, "docstore.json")
BATCH_SIZE = 500


def get_all_nodes(filings_dir: str):
    """
    Read all processed filings, parse into hierarchical nodes,
    attach metadata, and return all nodes and leaf nodes separately.
    """
    all_nodes = []

    dirs = sorted(os.listdir(filings_dir))
    for dir_name in dirs:
        parts = dir_name.rsplit("_", 1)
        if len(parts) != 2:
            continue
        ticker, year = parts

        content_path = os.path.join(filings_dir, dir_name, "content.txt")
        if not os.path.exists(content_path):
            continue

        with open(content_path, "r", encoding="utf-8") as f:
            text = f.read()

        doc = Document(
            text=text,
            metadata={"ticker": ticker, "year": year},
        )

        nodes = parser.get_nodes_from_documents([doc])

        for node in nodes:
            node.metadata["ticker"] = ticker
            node.metadata["year"] = year

        all_nodes.extend(nodes)
        print(f"  Parsed {dir_name}: {len(nodes)} nodes", flush=True)

    return all_nodes


if __name__ == "__main__":
    print("Parsing documents into hierarchical nodes...\n")
    all_nodes = get_all_nodes(PROCESSED_DATA_DIR)

    leaf_nodes = get_leaf_nodes(all_nodes)
    print(f"\nTotal nodes: {len(all_nodes)}")
    print(f"Leaf nodes (for retrieval): {len(leaf_nodes)}")

    # Initialize Chroma vector store
    print("\nInitializing Chroma vector store...", flush=True)
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)
    collection = client.get_or_create_collection("financial_filings")
    vector_store = ChromaVectorStore(chroma_collection=collection)

    # Initialize document store
    docstore = SimpleDocumentStore()
    docstore.add_documents(all_nodes)

    # Build storage context
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=docstore,
    )

    # Insert leaf nodes in batches to avoid Chroma compaction errors
    print(f"Building vector index in batches of {BATCH_SIZE}...", flush=True)
    index = None
    for i in range(0, len(leaf_nodes), BATCH_SIZE):
        batch = leaf_nodes[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (len(leaf_nodes) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"  Batch {batch_num}/{total_batches} "
              f"(nodes {i}–{min(i + BATCH_SIZE, len(leaf_nodes))})...",
              flush=True)
        if index is None:
            index = VectorStoreIndex(
                batch,
                storage_context=storage_context,
                embed_model=embed_model,
                show_progress=True,
            )
        else:
            for node in batch:
                index.insert_nodes([node])

    # Persist docstore
    docstore.persist(DOCSTORE_PATH)
    print(f"\nDocstore saved to: {DOCSTORE_PATH}")
    print(f"Vector store saved to: {VECTOR_STORE_DIR}")
    print("\nVector store construction complete.")