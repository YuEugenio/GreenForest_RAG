from __future__ import annotations

import os
from pathlib import Path
from typing import List

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

PERSIST_DIR = Path(__file__).parent / ".chroma"
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen-plus")

SYSTEM_PROMPT = (
    "你是一个专业助理。仅根据检索到的上下文回答，"
    "如果上下文不足以回答，就说不知道，不要编造。"
)


def build_retriever():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY. Please export it first.")

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OPENAI_BASE_URL,
        api_key=api_key,
        check_embedding_ctx_length=False,
        chunk_size=10,
    )
    vectorstore = Chroma(
        collection_name="docs",
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )
    return vectorstore.as_retriever(search_kwargs={"k": 4})


def build_llm():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY. Please export it first.")

    return ChatOpenAI(
        model=CHAT_MODEL,
        api_key=api_key,
        base_url=OPENAI_BASE_URL,
        streaming=True,
    )


def format_context(docs) -> str:
    return "\n\n".join(d.page_content for d in docs)


def chat_loop():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Missing OPENAI_API_KEY. Please export it first.")

    retriever = build_retriever()
    llm = build_llm()

    history: List = [SystemMessage(content=SYSTEM_PROMPT)]

    print("输入问题开始对话，输入 /exit 退出")
    while True:
        question = input("\nUser: ").strip()
        if not question:
            continue
        if question.lower() in {"/exit", "exit", "quit"}:
            break

        docs = retriever.invoke(question)
        context = format_context(docs)

        user_msg = (
            f"问题: {question}\n\n"
            f"上下文:\n{context}\n\n"
            "请基于上下文回答："
        )

        messages = history + [HumanMessage(content=user_msg)]

        print("\n刘雨桐的星怒😠：", end="", flush=True)
        answer_chunks = []
        for chunk in llm.stream(messages):
            if chunk.content:
                print(chunk.content, end="", flush=True)
                answer_chunks.append(chunk.content)
        print()

        history.append(HumanMessage(content=question))
        history.append(AIMessage(content="".join(answer_chunks)))


if __name__ == "__main__":
    chat_loop()
