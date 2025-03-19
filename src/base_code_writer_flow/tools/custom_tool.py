import os

import pandas as pd
from crewai.tools import BaseTool
from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from pydantic import BaseModel

from helpers import embeddingModel, load_jsonl_gz

load_dotenv()


class PineconeSearchInput(BaseModel):
    query: str


class CodeRetriever(BaseTool):
    name: str = "CodeRetriever"
    description: str = (
        "This tool gathers previous functions in code based on a similarity search to the query."
    )
    args_schema: type = PineconeSearchInput

    def _run(self, query: str) -> str:
        pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
        vectorstore = PineconeVectorStore(
            pc.Index("code-info"),
            embeddingModel("jinaai/jina-embeddings-v2-base-code"),
            "file_name",
        )

        source_data = pd.DataFrame(
            load_jsonl_gz(f"data/train/python_train_0.jsonl.gz")
        )[["docstring", "code"]]
        # Perform vector search
        docs = vectorstore.similarity_search(query, k=2)
        return "\n\n".join(
            source_data.loc[doc.metadata["function_index"], "code"] for doc in docs
        )
