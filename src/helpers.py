import gzip
import json

import pandas as pd
from fastembed import TextEmbedding
from langchain_core.retrievers import BaseRetriever
from langchain_pinecone import PineconeVectorStore


class embeddingModel:
    def __init__(self, model):
        self.model = TextEmbedding(model_name=model)

    def embed_query(self, doc):
        return list(self.model.embed(doc))[0].tolist()


class CustomRetriever(BaseRetriever):
    vectorstore: PineconeVectorStore

    def _get_relevant_documents(self, query):

        source_data = pd.DataFrame(
            load_jsonl_gz(f"data/train/python_train_0.jsonl.gz")
        )[["docstring", "code"]]
        # Perform vector search
        docs = self.vectorstore.similarity_search(query, k=2)
        # Fetch raw text
        outputs = []
        for doc in docs:
            docstring = source_data.loc[doc.metadata["function_index"], "code"]
            outputs.append(docstring)
        return outputs


def load_jsonl_gz(filename):
    data = []
    with gzip.open(filename, "rt") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def format_docs(docs):
    return "\n\n".join(doc for doc in docs)
