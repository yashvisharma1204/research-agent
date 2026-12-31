"""
rag/synthesiser.py
Layer 4 Upgraded: Synthesises answers with a built-in Self-Correction & Faithfulness Audit Loop.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
import json

from google.genai import types
from google.genai import errors as genai_errors

from config import cfg
from rag.retriever import RetrievalContext
from utils.gemini import get_client, generate_content as _gen

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a research assistant explaining papers to a student, using a knowledge graph and passages from the papers.

Content rules:
- Use ONLY the facts, passages and abstracts in the context. Never add outside knowledge.
- If the context only partly answers the question, answer that part and say in one sentence what is missing. If it cannot answer at all, say so in one sentence.
- Mention agreement or contradictions between sources only when it matters for the answer.

Writing rules:
- Start with the answer itself in 1-3 plain sentences. Never open with "Based on the provided context" or similar.
- Then add detail only if the question needs it: a short paragraph, or a few bullets (one idea each), or a numbered list for steps.
- Use **bold** for the key term or two. Use at most one level of headings (### Heading), and only for answers longer than about 150 words.
- Write maths inline in backticks, e.g. `W = W0 + BA`.
- Cite sources with their number in square brackets right after the claim, e.g. "...reduces trainable parameters 10,000x [1]." Use only the numbers listed under "Sources". Do not cite the knowledge graph facts separately and never write graph syntax such as (A) --[relation]--> (B), node ids, scores or confidence values.
- No closing summary, no "Sources" section (the app lists sources itself), no horizontal rules."""


_AUDIT_SYSTEM_PROMPT = """You are an independent scientific auditor and fact-checker for a Knowledge Graph RAG system.
Your job is to audit a generated answer against the provided retrieval context (Graph Triples and Document Excerpts).

Check for:
1. Hallucinations: Are there any claims, models, metrics, or relationships stated in the answer that are NOT supported by the context?
2. Distortion: Were entities or relationships misrepresented?

You must return a valid JSON object with EXACTLY these three keys:
{
  "is_faithful": true or false,
  "critique": "A brief explanation of any hallucinations or unsupported claims found (or 'None' if clean)",
  "corrected_answer": "If is_faithful is false, provide a fully corrected version of the answer removing or fixing ungrounded claims, keeping the same writing style, markdown and [n] citation markers. If true, leave this as an empty string."
}
Return ONLY valid JSON. No markdown code blocks, no preamble.
"""


def _format_triples(triples) -> str:
    if not triples:
        return "No graph facts found."
    lines = []
    for t in triples:
        lines.append(f"- {t.subject} | {t.predicate.replace('_', ' ')} | {t.obj}"
                     f" (confidence {t.confidence:.2f}, seen {t.mention_count}x)")
    return "\n".join(lines)


def _abstract_parts(entry: str) -> tuple[str, str]:
    """Paper abstracts arrive as "[<name> Abstract]: <text>"."""
    if entry.startswith("[") and " Abstract]: " in entry:
        name, text = entry[1:].split(" Abstract]: ", 1)
        return name, text
    return "", entry


def build_sources(context: RetrievalContext) -> list[str]:
    """Ordered, de-duplicated source documents (abstracts first, then
    passages). Their 1-based positions are the [n] citation numbers."""
    titles: list[str] = []
    for entry in context.paper_abstracts:
        name, _ = _abstract_parts(entry)
        if name and name not in titles:
            titles.append(name)
    for r in context.vector_results:
        if r.doc_id and r.doc_id not in titles:
            titles.append(r.doc_id)
    return titles


def _format_sources(context: RetrievalContext, sources: list[str]) -> str:
    if not sources:
        return "No source documents."
    num = {t: i for i, t in enumerate(sources, 1)}
    blocks = [f"[{i}] {t}" for i, t in enumerate(sources, 1)]
    for entry in context.paper_abstracts:
        name, text = _abstract_parts(entry)
        if name in num:
            blocks.append(f"Abstract of [{num[name]}]:\n{text}")
    for r in context.vector_results:
        blocks.append(f"Passage from [{num.get(r.doc_id, '?')}]:\n{r.text[:600]}")
    return "\n\n".join(blocks)


@dataclass
class Answer:
    question: str
    answer: str
    entity_seeds: list[str] = field(default_factory=list)
    graph_triple_count: int = 0
    vector_result_count: int = 0
    model: str = ""
    is_faithful: bool = True
    critique_notes: str = "None"
    # Source document titles; position i (1-based) is citation marker [i].
    sources: list[str] = field(default_factory=list)


class Synthesiser:
    def __init__(self):
        self._client = get_client()

    def answer(self, question: str, context: RetrievalContext) -> Answer:
        try: 
            sources = build_sources(context)
            prompt = f"""## Knowledge graph facts (subject | relation | object)

{_format_triples(context.graph_triples)}

## Sources (cite these as [n])

{_format_sources(context, sources)}

## Question

{question}"""

            # 1. Initial Generation Pass
            response = _gen(self._client, what="answer",
                model=cfg.LLM_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=_SYSTEM_PROMPT,
                    max_output_tokens=2048,
                ),
            )
            answer_text = (response.text or "").strip()
            logger.info("Initial synthesis complete (%d chars)", len(answer_text))

            # 2. Layer 4 Self-Correction Audit Pass
            audit_prompt = f"""
            Context Provided:
            - Graph facts: {_format_triples(context.graph_triples)}
            - Sources: {_format_sources(context, sources)}

            User Question: {question}

            Generated Answer to Audit:
            {answer_text}
            """

            is_faithful = True
            critique_notes = "None"

            try:
                audit_res = _gen(self._client, what="audit", retries=1,
                    model=cfg.LLM_MODEL,
                    contents=audit_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=_AUDIT_SYSTEM_PROMPT,
                        max_output_tokens=512,
                        response_mime_type="application/json",
                    ),
                )
                audit_data = json.loads((audit_res.text or "").strip())
                is_faithful = audit_data.get("is_faithful", True)
                critique_notes = audit_data.get("critique", "None")

                if not is_faithful and audit_data.get("corrected_answer"):
                    logger.warning("Layer 4 Self-Correction Triggered! Fixing ungrounded claims.")
                    answer_text = audit_data["corrected_answer"]
            except Exception as audit_exc:
                logger.warning("Layer 4 Audit pass encountered an error (proceeding with initial answer): %s", audit_exc)

            return Answer(
                question=question,
                answer=answer_text,
                entity_seeds=context.entity_names,
                graph_triple_count=len(context.graph_triples),
                vector_result_count=len(context.vector_results),
                model=cfg.LLM_MODEL,
                is_faithful=is_faithful,
                critique_notes=critique_notes,
                sources=sources,
            )

        except genai_errors.APIError as e:
            code = getattr(e, "code", None)
            if code == 429:
                logger.error("Gemini API Quota Exceeded!")
                return Answer(
                    question=question,
                    answer="⚠️ API Quota Reached. Please wait a minute.",
                    entity_seeds=[], graph_triple_count=0, vector_result_count=0,
                    model="Gemini", is_faithful=False, critique_notes="Rate Limit",
                )
            if code == 404:
                logger.error("Gemini Model Not Found! Check model string.")
                return Answer(
                    question=question,
                    answer="⚠️ Model deprecated. Please ensure the backend is using 'gemini-2.5-flash'.",
                    entity_seeds=[], graph_triple_count=0, vector_result_count=0,
                    model="Gemini", is_faithful=False, critique_notes="Model Not Found",
                )
            logger.error("Google API Error: %s", e)
            return Answer(
                question=question,
                answer="⚠️ Google API Connection Error.",
                entity_seeds=[], graph_triple_count=0, vector_result_count=0,
                model="Gemini", is_faithful=False, critique_notes=str(e),
            )