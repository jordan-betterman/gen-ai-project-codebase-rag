import os

from dotenv import load_dotenv
from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from helpers import CustomRetriever, embeddingModel, format_docs, load_jsonl_gz

load_dotenv()


def generate_basic_rag():
    pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

    text_field = "file_name"
    index = pc.Index("code-info")
    embeddings = embeddingModel("jinaai/jina-embeddings-v2-base-code")
    vectorstore = PineconeVectorStore(index, embeddings, text_field)

    retriever = CustomRetriever(vectorstore=vectorstore)
    template_prompt = hub.pull("rlm/rag-prompt")

    llm = ChatOpenAI(model="gpt-3.5-turbo", seed=0)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | template_prompt
        | llm
        | StrOutputParser()
    )
