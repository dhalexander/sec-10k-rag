import ollama
import os
import chromadb

from llama_index.core import PromptTemplate, QueryBundle, StorageContext, VectorStoreIndex
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.schema import TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.vector_stores.chroma import ChromaVectorStore

from config import VECTOR_STORE_DIR, EMBED_MODEL_NAME, LLM_MODEL_NAME, LLM_BACKEND

RETRIEVER_SIMILARITY_TOP_K: int = 5
DOCSTORE_PATH: str = os.path.join(VECTOR_STORE_DIR, "docstore.json")


class RAGSystem:
    def __init__(self):
        print("Initializing RAG system...", flush=True)

        # Initialize embedding model
        self._embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)

        # Initialize persistent Chroma vector store
        client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)
        collection = client.get_or_create_collection("financial_filings")
        vector_store = ChromaVectorStore(chroma_collection=collection)

        # Load docstore for parent node merging
        docstore = SimpleDocumentStore.from_persist_path(DOCSTORE_PATH)

        # Build storage context with both vector store and docstore
        self._storage_context = StorageContext.from_defaults(
            vector_store=vector_store,
            docstore=docstore,
        )

        # Build index from existing vector store (no re-embedding)
        self._index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=self._embed_model,
        )

        # Initialize LLM
        if LLM_BACKEND == "ollama":
            self._llm = Ollama(model=LLM_MODEL_NAME, request_timeout=300.0)
        elif LLM_BACKEND == "huggingface":
            self._llm = HuggingFaceLLM(model_name=LLM_MODEL_NAME)
        else:
            raise ValueError(f"Unsupported LLM_BACKEND: {LLM_BACKEND}")

        print("RAG system ready.", flush=True)

    def respond(self, query: str, ticker: str, year: str) -> tuple[str, TextNode]:
        """
        Given a query, ticker and year, return a generated response and
        the most relevant retrieved node.
        """
        query_bundle = QueryBundle(query)

        # Metadata filters for ticker and year
        filters = MetadataFilters(
            filters=[
                ExactMatchFilter(key="ticker", value=ticker),
                ExactMatchFilter(key="year", value=str(year)),
            ]
        )

        # Base retriever with metadata filtering
        base_retriever = self._index.as_retriever(
            similarity_top_k=RETRIEVER_SIMILARITY_TOP_K,
            filters=filters,
        )

        # Auto-merging retriever: upgrades child nodes to parent if enough
        # children from the same parent are retrieved
        retriever = AutoMergingRetriever(
            base_retriever,
            storage_context=self._storage_context,
            verbose=False,
        )

        # Retrieve candidate nodes
        retrieved_nodes = retriever.retrieve(query_bundle)

        if not retrieved_nodes:
            return "No relevant information found for this query.", None

        best_node = retrieved_nodes[0].node

        # Build context string from all retrieved nodes
        MAX_CONTEXT_CHARS = 6000
        context_parts = []
        total = 0
        for node in retrieved_nodes:
            content = node.node.get_content() if hasattr(node, 'node') else node.get_content()
            if total + len(content) > MAX_CONTEXT_CHARS:
                break
            context_parts.append(content)
            total += len(content)
        context_str = "\n\n".join(context_parts)

        # Prompt template
        prompt = PromptTemplate(
            """You are a financial analyst answering questions about a company's 10-K filing.
            Use only the context provided below. If the answer is not in the context, say so clearly.
            Do not make up information.

            Company: {ticker}
            Year: {year}

            Context:
            {context}

            Question: {query}

            Answer:""")

        # Generate response
        formatted_prompt = prompt.format(
            ticker=ticker,
            year=year,
            context=context_str,
            query=query,
        )

        raw_response = ollama.chat(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": formatted_prompt}],
            options={"num_predict": 512},
        )

        return raw_response["message"]["content"], best_node

        return str(response), best_node


if __name__ == "__main__":
    # Quick smoke test
    system = RAGSystem()

    test_cases = [
        ("What were the main risks faced by the company?", "ULTA", "2019"),
        ("What was the total revenue?", "CPRT", "2018"),
    ]

    for query, ticker, year in test_cases:
        print(f"\n{'='*60}")
        print(f"Ticker: {ticker} | Year: {year}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        response, node = system.respond(query, ticker, year)
        print(f"Response:\n{response}")
        if node:
            print(f"\nTop retrieved chunk (first 300 chars):\n{node.get_content()[:300]}")