# GreenForest_RAG

`GreenForest_RAG` is a small LangChain-based retrieval-augmented generation project built around a gardening and balcony-ecosystem document set.

## What is inside

- `Docs/`: the source knowledge-base files, including PDF, DOCX, and CSV materials
- `RAG.py`: builds a local Chroma vector store from the documents
- `ask.py`: starts a simple retrieval + chat loop over the indexed knowledge base

## What this project demonstrates

- loading mixed-format local business documents
- splitting documents into retrieval-friendly chunks
- embedding and indexing them with Chroma
- retrieving relevant context before generation
- answering questions with a “use retrieved context only” style prompt

## How to run

1. Install the required Python packages used in the scripts.
2. Export your provider settings:
   - `OPENAI_API_KEY`
   - `OPENAI_BASE_URL` (optional, defaults to DashScope-compatible endpoint)
   - `EMBEDDING_MODEL` (optional)
   - `CHAT_MODEL` (optional)
3. Build the vector store:

```bash
python RAG.py
```

4. Start the question-answer loop:

```bash
python ask.py
```

## Notes

- The local `.chroma/` directory is ignored because it can be regenerated.
- This repo focuses on the retrieval demo itself rather than a production-ready application layer.
