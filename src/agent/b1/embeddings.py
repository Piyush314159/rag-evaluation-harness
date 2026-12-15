from rageval.generation.http import post_json


def embed_nomic_passages(texts: list[str]) -> list[list[float]]:
    response = post_json(
        "http://127.0.0.1:11434/api/embed",
        {
            "model": "nomic-embed-text:v1.5",
            "input": [f"search_document: {text}" for text in texts],
            "truncate": False,
        },
    )
    return response["embeddings"]

def embed_nomic_query(claim: str) -> list[float]:
    response = post_json(
        "http://127.0.0.1:11434/api/embed",
        {
            "model": "nomic-embed-text:v1.5",
            "input": f"search_query: {claim}",
            "truncate": False,
        },
    )
    return response["embeddings"][0]


def embed_nomic_queries(claims: list[str]) -> list[list[float]]:
    response = post_json(
        "http://127.0.0.1:11434/api/embed",
        {
            "model": "nomic-embed-text:v1.5",
            "input": [f"search_query: {claim}" for claim in claims],
            "truncate": False,
        },
    )
    return response["embeddings"]

def embed_minilm_passages(texts: list[str]) -> list[list[float]]:
    response = post_json(
        "http://127.0.0.1:11434/api/embed",
        {
            "model": "all-minilm:l6-v2",
            "input": texts,
            "truncate": True,
        },
    )
    return response["embeddings"]

def embed_minilm_query(claim: str) -> list[float]:
    return embed_minilm_passages([claim])[0]

def embed_qwen_passages(texts: list[str]) -> list[list[float]]:
    response = post_json(
        "http://127.0.0.1:11434/api/embed",
        {
            "model": "qwen3-embedding:0.6b",
            "input": texts,
            "truncate": False,
        },
    )
    return response["embeddings"]

def embed_qwen_query(claim: str) -> list[float]:
    query = (
        "Instruct: Given a web search query, retrieve relevant passages "
        f"that answer the query\nQuery:{claim}"
    )
    return embed_qwen_passages([query])[0]
