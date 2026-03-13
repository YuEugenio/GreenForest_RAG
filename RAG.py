from __future__ import annotations

import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

docs_dir = Path(__file__).parent / "Docs"
persist_dir = Path(__file__).parent / ".chroma"

embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
openai_base_url = os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
openai_api_key = os.getenv("OPENAI_API_KEY")

if not openai_api_key:
    raise SystemExit("Missing OPENAI_API_KEY. Please export it before building the vector store.")

files = [p for p in docs_dir.rglob("*") if p.is_file() and not p.name.startswith(".")]

docs = []
for p in files:
    try:
        loader = UnstructuredLoader(str(p), languages=["zh", "en"])
        docs.extend(loader.load())
    except Exception as e:
        print(f"Skip {p}: {e}")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
chunks = splitter.split_documents(docs)

vs = Chroma(
    collection_name="docs",
    embedding_function=OpenAIEmbeddings(
        model=embedding_model,
        base_url=openai_base_url,
        api_key=openai_api_key,
        check_embedding_ctx_length=False,
        chunk_size=10,
    ),
    persist_directory=str(persist_dir),
)
from langchain_community.vectorstores.utils import filter_complex_metadata
chunks = filter_complex_metadata(chunks)

from langchain_community.vectorstores.utils import filter_complex_metadata
chunks = filter_complex_metadata(chunks)
vs.add_documents(chunks)

print("done:", len(chunks), "chunks ->", persist_dir)
