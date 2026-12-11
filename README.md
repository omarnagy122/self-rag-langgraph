# Self-RAG with LangGraph: chat with your PDF

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omarnagy122/self-rag-langgraph/blob/main/notebooks/self_rag.ipynb)

A self-correcting RAG agent. Instead of a fixed *retrieve → generate* chain, a LangGraph state machine **routes** the question, **grades** the retrieved chunks, **checks** its own answer for hallucination and usefulness, **rewrites** the query when retrieval fails, and finally **falls back to web search** (Tavily). A small FastAPI app with a web UI lets you upload a PDF and ask questions.

![Self-RAG workflow](docs/workflow.png)

## How it works

| Node / decision | Behaviour |
|---|---|
| Router | Structured-output LLM call decides `retrieve` (needs the PDF) or `direct` (small talk, general knowledge). Defaults to `retrieve` when unsure or on error |
| `Docs_Vector_Retrieve` | Chroma retriever over the uploaded PDF (`all-MiniLM-L6-v2`, token-based chunks of 500 with overlap 50) |
| `Grading_Documents` | LLM grades each chunk `yes/no` for relevance (parallel, max concurrency 5) |
| `Content_Generator` | Answers from the relevant chunks only (max three sentences) |
| `grade_generation` | Hallucination grader (is the answer grounded?) + answer grader (does it address the question?) |
| `Transform_User_Query` | Rewrites the question for better retrieval, or returns `question not relevant` |
| `Web_Search` | Tavily search (5 results) on the original question when the PDF cannot answer |
| `Give_Up` | Honest "no reliable grounded answer" message |

`MAX_ITERATIONS = 1` bounds the rewrite loop, and the graph runs with `recursion_limit=40`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Single-page web UI |
| `POST /upload` | Upload a PDF; builds a fresh Chroma collection |
| `POST /ask` | Body `{"question": "..."}`; starts a background job and returns `job_id` |
| `GET /status/{job_id}` | Poll for `running` / `done` (answer, sources, `web_searched`) / `error` |

In Colab the app is exposed with a temporary **Cloudflare quick tunnel** (the notebook downloads `cloudflared` and prints a `trycloudflare.com` URL).

## Run it

1. Open in Colab (badge above).
2. Add Colab secrets `GROQ_API_KEY` and `TAVILY_API_KEY`, and enable notebook access.
3. Run all cells; open the printed `trycloudflare.com` URL, upload a PDF, and ask questions.

## Limitations

- **Demo-grade server**: CORS is open to all origins, there is no authentication, and the retriever is a single global object (one document at a time, in memory). Do not expose it publicly beyond a short test session.
- LLM graders can be wrong; the pipeline reduces but does not eliminate hallucinations.
- Colab-first (`google.colab.userdata`); replace with `os.environ` to run locally.
- Model IDs on Groq change over time; update `model_name` if needed.
- `requirements.txt` is unpinned; pin it with `pip freeze` after a successful run.

## Reference

Self-RAG idea: Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*. This notebook implements the control-flow pattern with prompted LLM graders, not the original fine-tuned model.

## License

MIT, see [LICENSE](LICENSE).
