import gzip
import json
import os
import time

import click
import pandas as pd
from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

load_dotenv()


def load_jsonl_gz(filename):

    data = []
    with gzip.open(filename, "rt") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def _preproccess_for_embedding(
    dataset: pd.DataFrame, filename: str, chunk_size: int
) -> pd.DataFrame:

    text_splitter = RecursiveCharacterTextSplitter.from_language(
        Language.PYTHON, chunk_size=chunk_size, chunk_overlap=0
    )

    dataset["text_chunks"] = dataset["code"].apply(
        lambda x: text_splitter.split_text(x)
    )

    dataset = dataset.reset_index()
    dataset = dataset.explode("text_chunks")
    metadata = [
        {"function_index": idx, "file_name": filename}
        for idx in dataset["index"].to_list()
    ]
    return dataset, metadata


def embed_text(
    dataset: pd.DataFrame,
    model_name: str = "jinaai/jina-embeddings-v2-base-code",
    batch_size: int = 1,
) -> list[list[float]]:

    embeddings = []
    strings = dataset["text_chunks"].to_list()
    model = TextEmbedding(model_name=model_name, cuda=True)

    # Process in batches
    for i in tqdm(range(0, len(strings), batch_size)):
        batch_embeddings = list(model.embed(strings[i : i + batch_size]))
        embeddings = embeddings + batch_embeddings
    print("Made it past embeddings!")
    return embeddings


def create_text_embedding_df(filename: str, chunk_size: int) -> pd.DataFrame:

    data = pd.DataFrame(load_jsonl_gz(filename))[["docstring", "code"]]
    data, metadata = _preproccess_for_embedding(
        data, "python_train_0.jsonl.gz", chunk_size
    )
    embeddings = embed_text(data)

    upsertion_df = pd.DataFrame(
        {"values": embeddings, "metadata": metadata}
    ).reset_index()

    upsertion_df = upsertion_df.rename(columns={"index": "id"})
    upsertion_df["id"] = upsertion_df["id"].astype("str")
    return upsertion_df


def _initialize_pinecone():

    pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
    embed_dim = 768
    index_name = "code-info"

    if index_name in pc.list_indexes().names():
        pc.delete_index(index_name)

    pc.create_index(
        index_name,
        dimension=embed_dim,
        metric="euclidean",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    # wait a moment for the index to be fully initialized
    while not pc.describe_index(index_name).status["ready"]:
        time.sleep(1)

    return pc.Index(index_name)


@click.command()
@click.option(
    "--chunk_size", type=int, default=200, help="Size of Chunks for Text Embedding"
)
def main(chunk_size):
    print(chunk_size)
    index = _initialize_pinecone()
    master = create_text_embedding_df(
        "data/final/jsonl/train/python_train_0.jsonl.gz", chunk_size
    )
    print(master.head())
    index.upsert_from_dataframe(master)
    master.to_csv("data/chunked_data.csv", index=False)


if __name__ == "__main__":
    main()
