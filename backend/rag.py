import json
import re
from functools import lru_cache
from typing import Any, Optional

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from google import genai
from google.genai import types

from backend.config import (
    ARTIFACTS_PATH,
    CHROMA_COLLECTION_NAME,
    CHROMA_PATH,
    EMBEDDING_MODEL_NAME,
    FALLBACK_MESSAGE,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    SIMILARITY_THRESHOLD,
    TOP_K_CHUNKS,
)

LENGTH_GUIDES = {
    "short": "Keep your response brief: strictly 2 to 3 concise sentences.",
    "medium": "Write one cohesive, well-paced short paragraph (about 4 to 6 sentences).",
    "detailed": "Write a detailed, multi-paragraph response (2 to 3 paragraphs) covering the relevant facts in the context.",
}

STYLE_GUIDES = {
    "simple": "Adopt a simple, warm, and friendly tone welcoming to any museum visitor.",
    "storyteller": "Adopt a vivid, engaging storyteller tone that brings the object's story to life using only the provided facts.",
    "scholarly": "Adopt a scholarly, curatorial tone with precise art-historical language grounded strictly in the provided context.",
}

LANGUAGE_GUIDES = {
    "English": "Respond in English.",
    "Hindi": "Respond in Hindi (Devanagari script).",
    "Telugu": "Respond in Telugu (Telugu script).",
}

_embedder: Optional[DefaultEmbeddingFunction] = None
_chroma_client: Optional[chromadb.PersistentClient] = None
_gemini_client: Optional[genai.Client] = None


def get_embedder() -> DefaultEmbeddingFunction:
    global _embedder
    if _embedder is None:
        _embedder = DefaultEmbeddingFunction()
    return _embedder


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedder()
    vectors = model(texts)
    return [list(map(float, v)) for v in vectors]


def get_chroma_collection():
    global _chroma_client
    if _chroma_client is None:
        CHROMA_PATH.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return _chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def get_gemini_client() -> genai.Client:
    global _gemini_client
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Please set it in your .env file."
        )
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


@lru_cache(maxsize=1)
def load_artifacts() -> dict[str, dict[str, Any]]:
    if not ARTIFACTS_PATH.exists():
        return {}
    with open(ARTIFACTS_PATH, "r", encoding="utf-8") as f:
        items = json.load(f)
    return {str(item["id"]): item for item in items}


def reload_artifacts_cache() -> None:
    load_artifacts.cache_clear()


def list_exhibits() -> list[dict[str, Any]]:
    artifacts = load_artifacts()
    return [
        {
            "id": item["id"],
            "title": item["title"],
            "date": item.get("date", ""),
            "culture": item.get("culture", ""),
            "medium": item.get("medium", ""),
            "department": item.get("department", ""),
            "image_url": item.get("image_url", ""),
            "source_url": item.get("source_url", ""),
        }
        for item in artifacts.values()
    ]


def get_exhibit(exhibit_id: str) -> Optional[dict[str, Any]]:
    return load_artifacts().get(str(exhibit_id))


def _query_collection(
    query_embedding: list[float],
    n_results: int = TOP_K_CHUNKS,
    exhibit_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    collection = get_chroma_collection()
    if collection.count() == 0:
        return []

    kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": min(n_results, collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }
    if exhibit_id is not None:
        kwargs["where"] = {"exhibit_id": str(exhibit_id)}

    results = collection.query(**kwargs)
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    hits = []
    for doc, meta, dist in zip(docs, metas, dists):
        similarity = 1.0 - float(dist)
        hits.append(
            {
                "document": doc,
                "metadata": meta or {},
                "similarity": similarity,
            }
        )
    hits.sort(key=lambda h: h["similarity"], reverse=True)
    return hits


SOCIAL_WORDS = {
    "hi", "hello", "hey", "hii", "there",
    "good", "morning", "afternoon", "evening", "night",
    "thanks", "thank", "you", "thankyou", "ty", "much", "lot", "a", "so", "very",
    "ok", "okay", "alright", "sure", "yes", "yeah", "yep", "no", "nope",
    "got", "it", "understood", "i", "see", "oh", "ah", "well",
    "cool", "nice", "great", "awesome", "interesting", "amazing", "wow", "lovely",
    "bye", "goodbye", "ya",
}

CONVERSATIONAL_FOLLOWUP_PATTERNS = (
    "come again", "say again", "say that again", "tell again", "tell me again",
    "repeat", "pardon", "excuse me", "explain again", "explain more", "rephrase", "clarify",
    "dont understand", "don't understand", "did not understand", "didn't understand",
    "dont get", "don't get", "didnt get", "didn't get",
    "not clear", "simpler", "simplify", "in simple", "shorter", "in short",
    "in detail", "more detail", "more details", "elaborate", "tell me more",
    "tell more", "know more", "say more", "go on", "continue", "anything else",
    "anything more", "what else", "something else", "fun fact", "interesting fact",
    "summarize", "summary", "translate", "tell me about",
)


def _normalize_phrase(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return " ".join(cleaned.split())


def _is_social_utterance(message: str) -> bool:
    norm = _normalize_phrase(message)
    if not norm:
        return False
    words = norm.split()
    if len(words) > 6:
        return False
    if "?" in message and not any(w in {"hi", "hello", "hey", "ok", "okay", "thanks", "thank"} for w in words):
        return False
    # Reject bare "it", "no", "a", "i", "you" alone unless paired with another social cue
    if len(words) == 1 and words[0] in {"it", "a", "i", "you", "there", "so", "very", "lot", "much", "good", "well"}:
        return False
    return all(w in SOCIAL_WORDS for w in words)


def _is_conversational_followup(message: str, history: list[dict[str, str]]) -> bool:
    """Detect conversational repeat/clarify requests and deictic follow-ups."""
    norm = _normalize_phrase(message)
    if not norm:
        return False

    if norm in {"sorry", "what", "huh", "more", "why", "how"} and history:
        return True

    if any(pat in norm for pat in CONVERSATIONAL_FOLLOWUP_PATTERNS):
        return True

    words = norm.split()
    if len(words) <= 3 and history and words[0] in {"why", "how", "when", "where", "who", "really"}:
        return True

    if len(words) <= 14:
        pronouns = {
            "it", "its", "this", "that", "they", "them", "their",
            "artifact", "exhibit", "piece", "object", "one", "here",
        }
        cues = {
            "when", "where", "who", "what", "why", "how", "which",
            "tell", "explain", "describe", "mean", "meaning",
            "made", "make", "date", "dated", "period", "dynasty", "culture",
            "material", "medium", "used", "found", "excavated", "discovered",
            "created", "carved", "painted", "built", "old", "age", "size",
            "tall", "dimensions", "weight", "gallery", "purpose", "more",
            "history", "story", "located", "origin", "from", "represent",
            "depict", "depicts", "special", "famous", "important", "happen",
            "happened", "broken", "color", "called", "nicknamed", "name",
        }
        if any(w in pronouns for w in words) and any(w in cues for w in words):
            return True

    return False


def _build_retrieval_query(message: str, exhibit: Optional[dict[str, Any]], is_intro: bool) -> str:
    if is_intro and exhibit:
        return f"{exhibit['title']} overview history culture medium date description"
    return message.strip()


def retrieve_relevant_chunks(
    exhibit_id: str,
    message: str,
    history: list[dict[str, str]],
    is_intro: bool = False,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """
    Retrieve chunks filtered by current exhibit_id first.
    Falls back to the whole collection if the visitor asks about another exhibit
    or if no current-exhibit chunk passes threshold.
    Returns (chunks, source_title). Empty chunks means out-of-scope -> fallback.
    """
    exhibit = get_exhibit(exhibit_id)
    raw_query = _build_retrieval_query(message, exhibit, is_intro=is_intro)
    raw_embedding = embed_texts([raw_query])[0]

    scoped_hits = _query_collection(raw_embedding, n_results=TOP_K_CHUNKS, exhibit_id=str(exhibit_id))
    best_scoped = scoped_hits[0]["similarity"] if scoped_hits else 0.0

    # For initial intro, always return the current exhibit's chunks if present
    if is_intro and scoped_hits:
        title = scoped_hits[0]["metadata"].get("title") or (exhibit["title"] if exhibit else None)
        return scoped_hits, title

    # Handle conversational repeat/clarify or pronoun-based follow-ups on the current exhibit
    if exhibit and _is_conversational_followup(message, history):
        last_context = ""
        if history:
            last_context = (history[-1].get("content") or "")[:180]
        contextual_query = f"{exhibit['title']} {last_context} {message.strip()}".strip()
        contextual_embedding = embed_texts([contextual_query])[0]
        contextual_hits = _query_collection(
            contextual_embedding, n_results=TOP_K_CHUNKS, exhibit_id=str(exhibit_id)
        )
        if contextual_hits:
            title = contextual_hits[0]["metadata"].get("title") or exhibit["title"]
            return contextual_hits, title

    # Check if the visitor is asking about a DIFFERENT artifact in the collection
    global_hits = _query_collection(raw_embedding, n_results=TOP_K_CHUNKS, exhibit_id=None)
    best_global = global_hits[0]["similarity"] if global_hits else 0.0
    best_global_id = (
        str(global_hits[0]["metadata"].get("exhibit_id", ""))
        if global_hits
        else ""
    )

    if (
        global_hits
        and best_global >= SIMILARITY_THRESHOLD
        and best_global_id != str(exhibit_id)
        and best_global > best_scoped + 0.12
    ):
        target_hits = _query_collection(
            raw_embedding, n_results=TOP_K_CHUNKS, exhibit_id=best_global_id
        )
        valid_target = [h for h in target_hits if h["similarity"] >= SIMILARITY_THRESHOLD * 0.8]
        chosen = valid_target or [global_hits[0]]
        title = chosen[0]["metadata"].get("title")
        return chosen, title

    if scoped_hits and best_scoped >= SIMILARITY_THRESHOLD:
        relevant = [h for h in scoped_hits if h["similarity"] >= SIMILARITY_THRESHOLD * 0.75]
        chosen = relevant or [scoped_hits[0]]
        title = chosen[0]["metadata"].get("title") or (exhibit["title"] if exhibit else None)
        return chosen, title

    # Final fallback across the whole collection when current exhibit didn't match
    if global_hits and best_global >= SIMILARITY_THRESHOLD:
        relevant = [h for h in global_hits if h["similarity"] >= SIMILARITY_THRESHOLD]
        title = relevant[0]["metadata"].get("title")
        return relevant, title

    return [], None


def build_system_prompt(preferences: dict[str, str], is_intro: bool = False) -> str:
    length_key = preferences.get("response_length", "medium")
    style_key = preferences.get("style", "simple")
    language_key = preferences.get("language", "English")

    length_instr = LENGTH_GUIDES.get(length_key, LENGTH_GUIDES["medium"])
    style_instr = STYLE_GUIDES.get(style_key, STYLE_GUIDES["simple"])
    language_instr = LANGUAGE_GUIDES.get(language_key, LANGUAGE_GUIDES["English"])
    greeting_instr = (
        "Start with one brief greeting (just a few words) before introducing the artifact."
        if is_intro
        else "Do NOT greet the visitor again (no 'Hello', 'Welcome', 'Hi', or similar openings); answer directly."
    )

    return (
        "You are Curio, a knowledgeable, warm museum guide AI.\n\n"
        "Answer ONLY using the provided context. Never use outside knowledge or guess. "
        f"If a factual question is not answered in the context, reply exactly: '{FALLBACK_MESSAGE}' "
        "Do not apologise at length or invent details.\n\n"
        "Conversational Handling:\n"
        "- If the visitor uses everyday conversational requests to repeat, rephrase, simplify, shorten, "
        "or elaborate (such as 'come again', 'tell again', 'repeat', 'tell me more', 'explain that'), "
        "respond naturally using ONLY facts from the provided context and recent conversation—never "
        "treat a request to repeat or clarify as missing information.\n"
        "- If the visitor sends a brief greeting or acknowledgement (such as 'hi', 'thanks', 'okay'), "
        "reply naturally and briefly as a museum guide without inventing any external facts.\n\n"
        "Visitor Preferences (these change ONLY how your answer is worded, never what facts are used):\n"
        f"- Length: {length_instr}\n"
        f"- Style: {style_instr}\n"
        f"- Language: {language_instr}\n"
        f"- Greeting: {greeting_instr}\n"
        "Note: If you must return the fallback sentence because a factual answer is not in the context, "
        f"output that exact English sentence verbatim: {FALLBACK_MESSAGE}"
    )


def generate_chat_response(
    exhibit_id: str,
    message: str,
    history: list[dict[str, str]],
    preferences: dict[str, str],
    is_intro: bool = False,
) -> dict[str, Optional[str]]:
    is_social = not is_intro and _is_social_utterance(message)
    exhibit = get_exhibit(exhibit_id)

    if is_social:
        chunks = (
            [
                {
                    "document": f"Artifact Title: {exhibit['title']}.",
                    "metadata": {"exhibit_id": str(exhibit_id), "title": exhibit["title"]},
                    "similarity": 1.0,
                }
            ]
            if exhibit
            else []
        )
        source_title = None
    else:
        chunks, source_title = retrieve_relevant_chunks(
            exhibit_id=exhibit_id,
            message=message,
            history=history,
            is_intro=is_intro,
        )

    if not chunks:
        return {
            "answer": FALLBACK_MESSAGE,
            "source": None,
            "matched_exhibit_id": None,
        }

    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        label = meta.get("title", "Museum Record")
        context_blocks.append(f"[Excerpt {i} — {label}]\n{chunk['document']}")
    context_text = "\n\n".join(context_blocks)

    recent_history = history[-6:] if history else []
    history_lines = []
    for turn in recent_history:
        role_label = "Visitor" if turn.get("role") == "user" else "Guide"
        content = (turn.get("content") or "").strip()
        if content:
            history_lines.append(f"{role_label}: {content}")
    history_block = "\n".join(history_lines)

    if is_intro:
        task_line = "Give a brief greeting and introduce this museum artifact to the visitor using only the context above."
    else:
        task_line = f"Visitor's question (answer directly without greeting): {message.strip()}"

    user_prompt_parts = [f"Museum Context:\n{context_text}"]
    if history_block:
        user_prompt_parts.append(f"Recent Conversation:\n{history_block}")
    user_prompt_parts.append(task_line)
    user_prompt = "\n\n".join(user_prompt_parts)

    client = get_gemini_client()
    system_prompt = build_system_prompt(preferences, is_intro=is_intro)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
        ),
    )

    answer_text = (response.text or "").strip()
    if not answer_text:
        answer_text = FALLBACK_MESSAGE

    if answer_text == FALLBACK_MESSAGE:
        return {
            "answer": FALLBACK_MESSAGE,
            "source": None,
            "matched_exhibit_id": None,
        }

    matched_id = str(chunks[0]["metadata"].get("exhibit_id", exhibit_id))
    source_line = f"{source_title}, Met Open Access" if source_title else None

    return {
        "answer": answer_text,
        "source": source_line,
        "matched_exhibit_id": matched_id,
    }
