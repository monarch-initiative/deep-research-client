"""ToxIndex provider: Kiln document search and Sage conversation retrieval (issue #98).

ToxIndex (Insilica) serves curated toxicology datasets (Kiln), a regulatory and
scientific document index, live predictions (ToxJobs), and a conversational
agent (Sage) through its bearer-authenticated API
(``https://platform.toxindex.com/v1``, OpenAPI at ``/v1/openapi.json``).

What is wired up here:

- :meth:`ToxIndexProvider.research` (default model ``document-search``) runs
  full-text search over licensed Kiln document bricks via
  ``POST /tools/document_search``, condensing long or Markdown-templated
  prompts into succinct search queries and formatting ranked documents,
  matched passages, resolved publication IDs / source URLs, and SHA-256
  provenance as a :class:`ResearchResult`.
- :meth:`ToxIndexProvider.check_health` calls ``GET /whoami`` to verify the key
  and report account plan status.
- :meth:`ToxIndexProvider.retrieve_conversation` turns a finished Sage
  conversation (started in the web app) into a :class:`ResearchResult`. Sage
  still has no API route that submits a question (its A2A endpoint returns
  ``501 {"error": "not implemented"}``), so requesting ``--model sage`` raises
  :class:`NotImplementedError`.
"""

import asyncio
from collections import Counter
from datetime import datetime
import json
import logging
import re
from typing import Any, Literal, Optional
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator

from . import ResearchProvider
from ..exceptions import (
    MAX_DETAIL_CHARS,
    ProviderNotConfiguredError,
    ProviderTimeoutError,
    classify_status,
    truncate_detail,
)
from ..model_cards import ProviderModelCards, create_toxindex_model_cards
from ..models import ProviderConfig, ProviderHealth, ResearchResult
from ..provider_params import ToxIndexParams

logger = logging.getLogger(__name__)

__all__ = [
    "KilnDocument",
    "KilnIndexStatus",
    "KilnPassage",
    "KilnPublicationMetadata",
    "KilnSearchResponse",
    "SageMessages",
    "TOXINDEX_API_KEY_VAR",
    "TOXINDEX_DEFAULT_BASE_URL",
    "TOXINDEX_UNAVAILABLE_MESSAGE",
    "ToxIndexProvider",
    "kiln_search_result",
    "prepare_search_query",
    "sage_result",
]

TOXINDEX_DEFAULT_BASE_URL = "https://platform.toxindex.com/v1"

#: Environment variable carrying the ToxIndex bearer token.
TOXINDEX_API_KEY_VAR = "TOXINDEX_API_KEY"
#: Default per-request timeout when ``ProviderConfig.timeout`` is unset, named
#: once so the HTTP client and ``timeout_meaning`` cannot drift.
TOXINDEX_DEFAULT_TIMEOUT = 60
#: Default maximum length of a condensed Kiln full-text search query.
TOXINDEX_DEFAULT_QUERY_CHAR_LIMIT = 160
#: Maximum characters shown in the report title for the search query.
_REPORT_TITLE_QUERY_MAX_CHARS = 100

#: The only conversation backend the API knows; every agent route requires it.
SAGE_BACKEND = "sage-agent"

#: Attributes our calls in ToxIndex's logs, as its API invites clients to.
HARNESS_HEADERS = {"X-ToxIndex-Agent-Harness": "deep-research-client"}

#: Why Sage research cannot run yet, shared by the health detail and error text.
_NO_SUBMIT_ROUTE = "Sage has no API route to submit a question yet (A2A returns 501)"

TOXINDEX_UNAVAILABLE_MESSAGE = (
    "ToxIndex has no API route that submits a question to Sage yet: the REST "
    "API only reads conversations, and its A2A endpoint answers "
    "501 'not implemented'. Use the default `document-search` model for Kiln "
    "full-text search, or ask Sage at https://platform.toxindex.com and fetch "
    "the answer with `deep-research-client toxindex-conversation <id>`."
)

#: An inline citation in Sage's answer: ``[tc-45957cb5]``.
_CITATION_TAG = re.compile(r"\[(tc-[0-9a-f]+)\]")

#: The ``citation_id`` a tool result opens with. Tool output is text that is
#: only sometimes JSON, so read the one field rather than parse the whole body.
_CITATION_ID = re.compile(r'^\s*\{\s*"citation_id"\s*:\s*"(tc-[0-9a-f]+)"')

# Markdown cleanup patterns for condensing DisMech-style research templates
# into succinct Kiln full-text search queries.
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
_MD_LIST_PREFIX_RE = re.compile(r"^\s{0,3}(?:>\s?|(?:[-*+]|\d+\.)\s+)")
_MD_INLINE_MARKER_RE = re.compile(r"\*\*|__|`|\*")
_WHITESPACE_RE = re.compile(r"\s+")

#: Labeled fields in structured prompts (e.g. DisMech templates) whose values
#: name the primary search subject.
_SUBJECT_FIELD_LABELS = frozenset({
    "disease",
    "disease name",
    "target disease",
    "chemical",
    "chemical name",
    "substance",
    "substance name",
    "compound",
    "compound name",
    "drug",
    "drug name",
    "agent",
    "topic",
    "target",
    "subject",
    "cas",
    "cas number",
})

#: Template section headings whose body describes formatting rather than the
#: research subject (e.g. ``### Output Format`` in DisMech prompts).
_IGNORED_SECTION_HEADINGS = frozenset({
    "output format",
    "citation requirements",
    "citations",
    "formatting",
    "instructions",
    "notes",
})

#: Placeholder values in unfilled template fields that add noise to search.
_PLACEHOLDER_VALUE_RE = re.compile(
    r"^(?:\([^)]*\)|tbd|n/?a|none|unknown|optional|if available)$",
    re.IGNORECASE,
)

#: Generic instruction lead-ins stripped when condensing long research prompts.
_BOILERPLATE_LEADIN_RE = re.compile(
    r"^(?:"
    r"(?:please\s+)?(?:provide|write|generate|create|produce|prepare)\s+"
    r"(?:a\s+)?(?:comprehensive|detailed|thorough|structured|complete)?\s*"
    r"(?:research\s+)?(?:report|summary|overview|review|analysis)\s+"
    r"(?:on|about|of|for)\s+(?:the\s+)?"
    r"|focus\s+(?:specifically\s+)?on\s+(?:the\s+)?"
    r")",
    re.IGNORECASE,
)


class KilnPassage(BaseModel):
    """One matched passage returned by ``POST /tools/document_search``."""

    at: int = Field(description="Passage offset within the document")
    text: str


class KilnDocument(BaseModel):
    """One matched document returned by ``POST /tools/document_search``."""

    brick: str
    id: str
    name: str
    media_type: str = ""
    bytes: Optional[int] = None
    sha256: str = ""
    passages: list[KilnPassage] = Field(default_factory=list)

    @field_validator("sha256", mode="before")
    @classmethod
    def _normalize_sha256(cls, value: Any) -> str:
        """Normalize SHA-256 hex digests to lowercase so lookups never miss on case."""
        return value.lower() if isinstance(value, str) else ""


class KilnIndexStatus(BaseModel):
    """Index-building notice present on ``POST /tools/document_search`` when incomplete."""

    building: Optional[str] = None
    complete: Optional[bool] = None
    documents_outstanding: Optional[int] = None
    note: Optional[str] = None
    slices_total: Optional[int] = None
    slices_written: Optional[int] = None


class KilnPublicationMetadata(BaseModel):
    """Resolvable publication metadata resolved from Kiln tables (``lit-works``, etc.)."""

    title: Optional[str] = None
    first_author: Optional[str] = None
    publication_year: Optional[int] = None
    venue_name: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[int] = None
    pmcid: Optional[str] = None
    openalex: Optional[str] = None
    url: Optional[str] = None
    is_retracted: Optional[bool] = None

    @field_validator("doi", mode="before")
    @classmethod
    def _normalize_doi(cls, value: Any) -> Optional[str]:
        """Strip URL or ``doi:`` prefixes so DOIs deduplicate and link cleanly."""
        if not isinstance(value, str):
            return None
        cleaned = value.strip()
        for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
            if cleaned.casefold().startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip()
                break
        return cleaned or None

    def canonical_id(self) -> Optional[str]:
        """Return the highest-priority resolvable publication ID for deduplication.

        >>> KilnPublicationMetadata(pmid=37213006, doi="10.1007/s11356-023-27747-y").canonical_id()
        'PMID:37213006'
        >>> KilnPublicationMetadata(doi="10.5772/62454", openalex="W2443146661").canonical_id()
        'DOI:10.5772/62454'
        """
        if self.pmid:
            return f"PMID:{self.pmid}"
        if self.doi:
            return f"DOI:{self.doi.lower()}"
        if self.pmcid:
            return f"PMCID:{self.pmcid.upper()}"
        if self.openalex:
            return f"OpenAlex:{self.openalex.upper()}"
        if self.url:
            return self.url
        return None

    def resolvable_ids(self) -> list[str]:
        """Return all resolvable publication identifiers in display order.

        >>> KilnPublicationMetadata(pmid=37213006, pmcid="PMC10293331", doi="10.1007/s11356-023-27747-y").resolvable_ids()
        ['PMID:37213006', 'PMCID:PMC10293331', 'DOI:10.1007/s11356-023-27747-y']
        """
        ids: list[str] = []
        if self.pmid:
            ids.append(f"PMID:{self.pmid}")
        if self.pmcid:
            ids.append(f"PMCID:{self.pmcid}")
        if self.doi:
            ids.append(f"DOI:{self.doi}")
        if self.openalex:
            ids.append(f"OpenAlex:{self.openalex}")
        return ids

    def resolvable_url(self) -> Optional[str]:
        """Return a direct resolvable URL for this publication when available.

        Prefers DOI over PMID (the opposite of :meth:`canonical_id`) so the
        clickable link lands on the publisher's version of record.
        """
        if self.doi:
            return f"https://doi.org/{self.doi}"
        if self.pmid:
            return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"
        if self.pmcid:
            return f"https://pmc.ncbi.nlm.nih.gov/articles/{self.pmcid}/"
        if self.openalex:
            return f"https://openalex.org/{self.openalex}"
        return self.url


class KilnSearchResponse(BaseModel):
    """``POST /tools/document_search`` response payload."""

    documents: list[KilnDocument] = Field(default_factory=list)
    index: Optional[KilnIndexStatus] = None


class SageContentBlock(BaseModel):
    """One block of a Sage message, as the API's ``ContentBlock`` schema has it."""

    type: str
    text: Optional[str] = None
    thinking: Optional[str] = None
    id: Optional[str] = None
    name: Optional[str] = None
    arguments: dict[str, Any] = Field(default_factory=dict)


class SageMessage(BaseModel):
    """One message of a Sage conversation (the API's ``Message`` schema)."""

    role: Literal["user", "assistant", "toolResult"]
    content: list[SageContentBlock]
    timestamp: int = Field(description="Milliseconds since the epoch")
    toolCallId: Optional[str] = None
    toolName: Optional[str] = None
    isError: bool = False

    def texts(self) -> list[str]:
        """Return the text of this message's text blocks, in order."""
        return [block.text for block in self.content if block.type == "text" and block.text]


class SageMessages(BaseModel):
    """``GET /agent/{conversation}/messages``: the history, and whether Sage is still at it."""

    messages: list[SageMessage]
    running: bool


def _cited_tool_calls(messages: list[SageMessage]) -> dict[str, tuple[SageContentBlock, SageMessage]]:
    """Map each citation id to the tool call that produced it and its result.

    Args:
        messages: A conversation's history.

    Returns:
        Citation id -> (the assistant's toolCall block, the toolResult message)
    """
    calls = {
        block.id: block
        for message in messages
        if message.role == "assistant"
        for block in message.content
        if block.type == "toolCall" and block.id
    }
    cited = {}
    for message in messages:
        texts = message.texts()
        if message.role != "toolResult" or not texts:
            continue
        match = _CITATION_ID.match(texts[0])
        if match and message.toolCallId in calls:
            cited[match.group(1)] = (calls[message.toolCallId], message)
    return cited


def _messages_path(conversation_id: str) -> str:
    """Return the API path for a conversation's messages, the id escaped as one segment.

    The id arrives from the command line, so a ``?``, ``#`` or ``/`` in it must
    not reshape the request into some other route.

    >>> _messages_path("6c906ccf-a1e9-4dc7-820f-5d4626155e9f")
    '/agent/6c906ccf-a1e9-4dc7-820f-5d4626155e9f/messages'
    >>> _messages_path("abc?x=1#/y")
    '/agent/abc%3Fx%3D1%23%2Fy/messages'
    """
    return f"/agent/{quote(conversation_id, safe='')}/messages"


def _format_citation(citation_id: str, call: SageContentBlock) -> str:
    """Render one citation as the tool call behind it.

    >>> block = SageContentBlock(type="toolCall", id="toolu_1",
    ...                          name="tox_chemical_identity",
    ...                          arguments={"identifier": "carbamate"})
    >>> _format_citation("tc-45957cb5", block)
    '[tc-45957cb5] tox_chemical_identity {"identifier": "carbamate"} (tool call toolu_1)'
    """
    arguments = json.dumps(call.arguments, ensure_ascii=False)
    return f"[{citation_id}] {call.name} {arguments} (tool call {call.id})"


def sage_result(
    conversation: SageMessages,
    conversation_id: str,
    provider: str = "toxindex",
    model: str = "sage",
) -> ResearchResult:
    """Build a research result from a finished Sage conversation.

    The question is the first user message and the report is the text of the
    last assistant message. Citations are the ``[tc-...]`` tags in that report,
    in order of first use, each resolved to the tool call that produced it.

    Args:
        conversation: The parsed ``/messages`` response.
        conversation_id: The id the conversation was fetched by.
        provider: Provider name to record on the result.
        model: Model name to record on the result.

    Returns:
        The research result

    Raises:
        ValueError: If the conversation is empty, still running, or did not
            end on an answer (Sage asked a question back, for instance).

    >>> sage_result(SageMessages(messages=[], running=False), "nope")
    Traceback (most recent call last):
    ...
    ValueError: ToxIndex conversation nope has no messages; the API answers an unknown id this way too, so check the id
    """
    messages = conversation.messages
    if not messages:
        raise ValueError(
            f"ToxIndex conversation {conversation_id} has no messages; the API "
            "answers an unknown id this way too, so check the id"
        )
    if conversation.running:
        raise ValueError(
            f"ToxIndex conversation {conversation_id} is still running; fetch it again once Sage has answered"
        )
    final = messages[-1]
    if final.role != "assistant" or not final.texts():
        raise ValueError(
            f"ToxIndex conversation {conversation_id} does not end on an answer "
            f"(its last message is a {final.role} message); finish it in the ToxIndex app"
        )
    questions = [message for message in messages if message.role == "user" and message.texts()]
    if not questions:
        raise ValueError(f"ToxIndex conversation {conversation_id} has no question in it")

    markdown = "\n\n".join(final.texts())
    cited = _cited_tool_calls(messages)
    used = list(dict.fromkeys(_CITATION_TAG.findall(markdown)))
    unresolved = [citation_id for citation_id in used if citation_id not in cited]
    if unresolved:
        logger.warning(
            f"{len(unresolved)} citation(s) in ToxIndex conversation {conversation_id} "
            f"match no tool result: {', '.join(unresolved)}"
        )
    tool_calls = [
        block for message in messages if message.role == "assistant"
        for block in message.content if block.type == "toolCall"
    ]
    start_time = datetime.fromtimestamp(messages[0].timestamp / 1000)
    end_time = datetime.fromtimestamp(final.timestamp / 1000)
    return ResearchResult(
        markdown=markdown,
        citations=[
            _format_citation(citation_id, cited[citation_id][0])
            for citation_id in used if citation_id in cited
        ],
        provider=provider,
        model=model,
        query="\n\n".join(questions[0].texts()),
        start_time=start_time,
        end_time=end_time,
        duration_seconds=(end_time - start_time).total_seconds(),
        provider_config={
            "conversation_id": conversation_id,
            "retrieval_mode": "toxindex_conversation",
        },
        run_metadata={
            "tool_calls": len(tool_calls),
            "tools_used": dict(Counter(block.name for block in tool_calls)),
            "failed_tool_calls": sum(
                1 for message in messages if message.role == "toolResult" and message.isError
            ),
            "unresolved_citations": unresolved,
        },
    )


def _strip_frontmatter(text: str) -> str:
    """Remove leading YAML frontmatter from a Markdown prompt if present."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return text
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "\n".join(lines[idx + 1 :])
    return text


def _clean_markdown_inline(text: str) -> str:
    """Strip inline Markdown syntax (links, images, code, emphasis) from one line."""
    cleaned = _MD_IMAGE_RE.sub(r"\1", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_INLINE_MARKER_RE.sub("", cleaned)
    cleaned = cleaned.replace("|", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _truncate_at_word_boundary(text: str, limit: int) -> str:
    """Truncate text near a word boundary so search terms are not cut mid-word.

    >>> _truncate_at_word_boundary("bisphenol A genotoxicity", 160)
    'bisphenol A genotoxicity'
    >>> _truncate_at_word_boundary("alpha beta gamma delta", 15)
    'alpha beta'
    """
    if len(text) <= limit:
        return text
    if text[limit].isspace() or text[limit - 1].isspace():
        return text[:limit].rstrip(" ,;:-")
    truncated = text[:limit].rstrip()
    last_space = truncated.rfind(" ")
    if last_space >= limit // 2:
        truncated = truncated[:last_space]
    return truncated.rstrip(" ,;:-")


def prepare_search_query(
    query: str,
    char_limit: int = TOXINDEX_DEFAULT_QUERY_CHAR_LIMIT,
) -> str:
    """Condense a user prompt into a succinct query for ToxIndex Kiln search.

    ToxIndex's ``POST /tools/document_search`` runs full-text search across
    every term in ``query``; long Markdown research templates (such as DisMech
    prompts) contain section boilerplate that drops recall to zero. Short
    plain-text queries pass through cleaned; structured multi-line Markdown
    prompts extract labeled subject fields (e.g. ``Disease Name`` or
    ``Chemical``) plus the opening substantive prose, stripped of generic
    report-writing lead-ins and bounded at a word boundary to ``char_limit``.

    Args:
        query: Raw research query or Markdown template.
        char_limit: Maximum characters to send to ``POST /tools/document_search``.

    Returns:
        A succinct plain-text search query.

    Raises:
        ValueError: If the query is empty after sanitization.

    >>> prepare_search_query("bisphenol A genotoxicity")
    'bisphenol A genotoxicity'
    >>> prepare_search_query("# Template\\n- **Disease Name:** Contact Dermatitis\\n- **MONDO ID:** (if available)\\n\\nPlease provide a comprehensive research report on the pathophysiology of **Contact Dermatitis**.")
    'pathophysiology of Contact Dermatitis.'
    """
    body = _strip_frontmatter(query)
    raw_lines = [line.strip() for line in body.splitlines()]
    non_empty = [line for line in raw_lines if line and not line.startswith("```")]
    if not non_empty:
        raise ValueError("ToxIndex search query is empty after sanitization")

    has_structure = any(
        _MD_HEADING_RE.match(line) or _MD_LIST_PREFIX_RE.match(line)
        for line in non_empty
    )

    # Short, unstructured queries: clean inline markdown and return directly.
    if not has_structure:
        plain = _clean_markdown_inline(" ".join(non_empty))
        if not plain:
            raise ValueError("ToxIndex search query is empty after sanitization")
        if len(plain) > char_limit:
            plain = _BOILERPLATE_LEADIN_RE.sub("", plain).strip() or plain
        return _truncate_at_word_boundary(plain, char_limit)

    subjects: list[str] = []
    prose_lines: list[str] = []
    fallback_headings: list[str] = []
    skip_section = False

    for line in non_empty:
        heading_match = _MD_HEADING_RE.match(line)
        if heading_match:
            heading_text = _clean_markdown_inline(heading_match.group(1))
            skip_section = heading_text.casefold() in _IGNORED_SECTION_HEADINGS
            if heading_text and not skip_section:
                fallback_headings.append(heading_text)
            continue

        if skip_section:
            continue

        is_list_item = bool(_MD_LIST_PREFIX_RE.match(line))
        stripped = line
        while True:
            updated = _MD_LIST_PREFIX_RE.sub("", stripped)
            if updated == stripped:
                break
            stripped = updated
        cleaned = _clean_markdown_inline(stripped)
        if not cleaned:
            continue

        if is_list_item and ":" in cleaned:
            label, value = cleaned.split(":", 1)
            label_norm = label.strip().casefold()
            value_clean = value.strip(" \t:-")
            if (
                label_norm in _SUBJECT_FIELD_LABELS
                and value_clean
                and not _PLACEHOLDER_VALUE_RE.match(value_clean)
            ):
                if value_clean.casefold() not in {s.casefold() for s in subjects}:
                    subjects.append(value_clean)
            continue

        if not is_list_item:
            condensed_line = _BOILERPLATE_LEADIN_RE.sub("", cleaned).strip()
            if condensed_line:
                prose_lines.append(condensed_line)

    parts: list[str] = []
    prose_text = " ".join(prose_lines)
    for subject in subjects:
        if subject.casefold() not in prose_text.casefold():
            parts.append(subject)
    if prose_text:
        parts.append(prose_text)

    if not parts:
        # Structured prompt with no prose or recognized subject labels: fall
        # back to cleaned non-heading lines, then headings.
        fallback_lines = [
            _clean_markdown_inline(_MD_LIST_PREFIX_RE.sub("", line))
            for line in non_empty
            if not _MD_HEADING_RE.match(line)
        ]
        parts = [line for line in fallback_lines if line] or fallback_headings

    combined = _WHITESPACE_RE.sub(" ", " ".join(parts)).strip()
    if not combined:
        raise ValueError("ToxIndex search query is empty after sanitization")
    return _truncate_at_word_boundary(combined, char_limit)


# Security invariant: every value interpolated into SQL for POST /tools/kiln_query
# MUST be validated against one of these strict allowlist patterns first.
_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PMCID_FROM_NAME_RE = re.compile(r"^(PMC\d+)\b", re.IGNORECASE)
_PMCID_EXACT_RE = re.compile(r"^PMC\d+$")
_OPENALEX_ID_RE = re.compile(r"^W\d+$")
_CRAWLER_BRICK_RE = re.compile(r"^crawler-[a-z0-9-]+$")


def _extract_pmcid_from_name(name: str) -> Optional[str]:
    """Extract a PMCID from a Kiln filename like ``PMC10293331.1.xml``.

    >>> _extract_pmcid_from_name("PMC10293331.1.xml")
    'PMC10293331'
    >>> _extract_pmcid_from_name("cf4963ad.pdf")
    """
    match = _PMCID_FROM_NAME_RE.match(name)
    return match.group(1).upper() if match else None


def _parse_ndjson(text: str) -> list[dict[str, Any]]:
    """Parse newline-delimited JSON rows returned by ``POST /tools/kiln_query``.

    Malformed lines are skipped with a warning so one bad row cannot discard
    the rest of a best-effort metadata batch.

    >>> _parse_ndjson('{"a": 1}\\n{"a": 2}\\n')
    [{'a': 1}, {'a': 2}]
    """
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            logger.warning("Skipping malformed NDJSON line from kiln_query: %s", exc)
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def _extract_year(value: Any) -> Optional[int]:
    """Extract a 4-digit year from a string or int timestamp/date column.

    >>> _extract_year("2024-05-01T00:00:00Z")
    2024
    >>> _extract_year(2023)
    2023
    >>> _extract_year("not-a-date")
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value if 1000 <= value <= 9999 else None
    if isinstance(value, str) and len(value) >= 4 and value[:4].isdigit():
        if len(value) == 4 or value[4] in ("-", "/", "T", " "):
            return int(value[:4])
    return None


def _openweb_lookup_sql(shas: list[str]) -> Optional[str]:
    """Build SQL to resolve ``lit-openweb`` SHA-256 digests to OpenAlex IDs."""
    valid = [sha.lower() for sha in shas if _HEX_SHA256_RE.match(sha.lower())]
    if not valid:
        return None
    quoted = ", ".join(f"'{sha}'" for sha in dict.fromkeys(valid))
    return (
        f"SELECT openalex, document_sha256 FROM lit_openweb__pdf "
        f"WHERE document_sha256 IN ({quoted}) LIMIT {len(valid) * 2}"
    )


def _works_lookup_sql(openalex_ids: list[str], pmcids: list[str]) -> Optional[str]:
    """Build SQL to resolve OpenAlex IDs and PMCIDs against ``lit_works__work``."""
    valid_oa = list(dict.fromkeys(oa for oa in openalex_ids if _OPENALEX_ID_RE.match(oa)))
    valid_pmc = list(
        dict.fromkeys(pmc.upper() for pmc in pmcids if _PMCID_EXACT_RE.match(pmc.upper()))
    )
    where_clauses: list[str] = []
    if valid_oa:
        quoted_oa = ", ".join(f"'{oa}'" for oa in valid_oa)
        where_clauses.append(f"openalex IN ({quoted_oa})")
    if valid_pmc:
        quoted_pmc = ", ".join(f"'{pmc}'" for pmc in valid_pmc)
        where_clauses.append(f"pmcid IN ({quoted_pmc})")
    if not where_clauses:
        return None
    limit = max(20, (len(valid_oa) + len(valid_pmc)) * 2)
    return (
        "SELECT openalex, doi, pmid, pmcid, title, first_author, "
        "publication_year, venue_name, oa_url, is_retracted "
        f"FROM lit_works__work WHERE {' OR '.join(where_clauses)} LIMIT {limit}"
    )


def _sccs_lookup_sql(shas: list[str]) -> Optional[str]:
    """Build SQL to resolve ``sccs-opinions`` SHA-256 digests to opinion metadata."""
    valid = list(dict.fromkeys(sha.lower() for sha in shas if _HEX_SHA256_RE.match(sha.lower())))
    if not valid:
        return None
    quoted = ", ".join(f"'{sha}'" for sha in valid)
    return (
        "SELECT document_sha256, title, opinion_url, sccs_reference, "
        "publication_date, committee FROM sccs_opinions__opinions "
        f"WHERE document_sha256 IN ({quoted}) LIMIT {len(valid) * 2}"
    )


def _crawler_lookup_sql(shas_by_brick: dict[str, list[str]]) -> Optional[str]:
    """Build a batched ``UNION ALL`` SQL query to resolve ``crawler-*`` source URLs."""
    selects: list[str] = []
    total = 0
    for brick, shas in shas_by_brick.items():
        if not _CRAWLER_BRICK_RE.match(brick):
            continue
        valid = list(dict.fromkeys(sha.lower() for sha in shas if _HEX_SHA256_RE.match(sha.lower())))
        if not valid:
            continue
        table = f"{brick.replace('-', '_')}__documents"
        quoted = ", ".join(f"'{sha}'" for sha in valid)
        selects.append(
            f"SELECT document_sha256, url, source_domain, source_timestamp "
            f"FROM {table} WHERE document_sha256 IN ({quoted})"
        )
        total += len(valid)
    if not selects:
        return None
    return " UNION ALL ".join(selects) + f" LIMIT {max(20, total * 2)}"


def _parse_pmid(value: Any) -> Optional[int]:
    """Parse a positive integer PMID from an int or all-digit string."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value if value > 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed > 0 else None
    return None


def _works_row_to_metadata(row: dict[str, Any]) -> Optional[KilnPublicationMetadata]:
    """Convert one ``lit_works__work`` row into :class:`KilnPublicationMetadata`."""
    try:
        return KilnPublicationMetadata(
            title=row.get("title") or None,
            first_author=row.get("first_author") or None,
            publication_year=_extract_year(row.get("publication_year")),
            venue_name=row.get("venue_name") or None,
            doi=row.get("doi") or None,
            pmid=_parse_pmid(row.get("pmid")),
            pmcid=row.get("pmcid") or None,
            openalex=row.get("openalex") or None,
            url=row.get("oa_url") or None,
            is_retracted=row.get("is_retracted") if isinstance(row.get("is_retracted"), bool) else None,
        )
    except ValidationError as exc:
        logger.warning("Skipping invalid lit_works__work metadata row: %s", exc)
        return None


def _sccs_row_to_metadata(row: dict[str, Any]) -> Optional[tuple[str, KilnPublicationMetadata]]:
    """Convert one ``sccs_opinions__opinions`` row into ``(sha256, metadata)``."""
    raw_sha = row.get("document_sha256")
    if not isinstance(raw_sha, str) or not raw_sha:
        return None
    try:
        meta = KilnPublicationMetadata(
            title=row.get("title") or None,
            first_author=row.get("committee") or "SCCS",
            publication_year=_extract_year(row.get("publication_date")),
            venue_name=row.get("sccs_reference") or None,
            url=row.get("opinion_url") or None,
        )
    except ValidationError as exc:
        logger.warning("Skipping invalid sccs_opinions metadata row: %s", exc)
        return None
    return raw_sha.lower(), meta


def _crawler_row_to_metadata(row: dict[str, Any]) -> Optional[tuple[str, KilnPublicationMetadata]]:
    """Convert one ``crawler_*__documents`` row into ``(sha256, metadata)``."""
    raw_sha = row.get("document_sha256")
    raw_url = row.get("url")
    if not isinstance(raw_sha, str) or not raw_sha or not isinstance(raw_url, str) or not raw_url:
        return None
    try:
        meta = KilnPublicationMetadata(
            venue_name=row.get("source_domain") or None,
            publication_year=_extract_year(row.get("source_timestamp")),
            url=raw_url,
        )
    except ValidationError as exc:
        logger.warning("Skipping invalid crawler metadata row: %s", exc)
        return None
    return raw_sha.lower(), meta


def _kiln_document_url(base_url: str, brick: str, document_id: str) -> str:
    """Return the ToxIndex API URL for one Kiln document."""
    return f"{base_url.rstrip('/')}/kiln/document/{quote(brick, safe='')}/{quote(document_id, safe='')}"


def _format_kiln_citation(
    doc: KilnDocument,
    base_url: str,
    metadata: Optional[KilnPublicationMetadata] = None,
) -> str:
    """Format one Kiln document as a resolvable citation string.

    When publication metadata was resolved (PMID, PMCID, DOI, OpenAlex), lead
    with bibliographic details and resolvable identifiers; otherwise fall back
    to the Kiln brick, document ID, filename, SHA-256 prefix, and API URL.

    >>> doc = KilnDocument(brick="lit-fulltext", id="b68d826c", name="PMC10293331.1.xml", sha256="b68d826cfe2b686c")
    >>> _format_kiln_citation(doc, "https://platform.toxindex.com/v1")
    '[lit-fulltext/b68d826c] PMC10293331.1.xml (sha256:b68d826cfe2b, https://platform.toxindex.com/v1/kiln/document/lit-fulltext/b68d826c)'
    >>> meta = KilnPublicationMetadata(title="Risks of Environmental Genotoxicants", first_author="Sabry Mohamed Attia", publication_year=2016, venue_name="InTech eBooks", doi="10.5772/62454", openalex="W2443146661")
    >>> _format_kiln_citation(doc, "https://platform.toxindex.com/v1", meta)
    'Sabry Mohamed Attia (2016). Risks of Environmental Genotoxicants. InTech eBooks. DOI:10.5772/62454 | OpenAlex:W2443146661 | https://doi.org/10.5772/62454'
    """
    if metadata and metadata.resolvable_ids():
        parts: list[str] = []
        author = metadata.first_author or "Unknown author"
        year = metadata.publication_year or "n.d."
        title = metadata.title or doc.name
        parts.append(f"{author} ({year}). {title}.")
        if metadata.venue_name:
            parts.append(f"{metadata.venue_name}.")
        id_parts = list(metadata.resolvable_ids())
        resolved_url = metadata.resolvable_url()
        if resolved_url and resolved_url not in id_parts:
            id_parts.append(resolved_url)
        parts.append(" | ".join(id_parts))
        return " ".join(parts)

    if metadata and metadata.url:
        title = metadata.title or doc.name
        qualifiers = [q for q in (metadata.venue_name, str(metadata.publication_year) if metadata.publication_year else None) if q]
        suffix = f" ({', '.join(qualifiers)})" if qualifiers else ""
        return f"{title}{suffix} — {metadata.url}"

    url = _kiln_document_url(base_url, doc.brick, doc.id)
    details = []
    if doc.sha256:
        details.append(f"sha256:{doc.sha256[:12]}")
    details.append(url)
    return f"[{doc.brick}/{doc.id}] {doc.name} ({', '.join(details)})"


def _quote_passage(text: str) -> str:
    """Render a passage as a Markdown blockquote."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(f"> {line}" for line in lines)


def _deduplicate_kiln_documents(
    documents: list[KilnDocument],
    metadata_by_sha256: dict[str, KilnPublicationMetadata],
) -> list[tuple[KilnDocument, Optional[KilnPublicationMetadata], list[str], list[KilnPassage]]]:
    """Deduplicate Kiln search hits by canonical publication ID (or SHA-256).

    Returns a list of ``(primary_doc, metadata, bricks, merged_passages)`` in
    rank order of first appearance.
    """
    deduped: list[tuple[KilnDocument, Optional[KilnPublicationMetadata], list[str], list[KilnPassage]]] = []
    index_by_key: dict[str, int] = {}

    normalized_meta = {k.lower(): v for k, v in metadata_by_sha256.items()}

    for doc in documents:
        sha_key = doc.sha256.lower()
        meta = normalized_meta.get(sha_key)
        canonical = meta.canonical_id() if meta else None
        if not canonical:
            pmcid = _extract_pmcid_from_name(doc.name)
            canonical = f"PMCID:{pmcid}" if pmcid else (sha_key or f"{doc.brick}/{doc.id}")

        if canonical in index_by_key:
            existing_idx = index_by_key[canonical]
            primary_doc, existing_meta, bricks, passages = deduped[existing_idx]
            if doc.brick not in bricks:
                bricks.append(doc.brick)
            seen_passages = {(p.at, p.text) for p in passages}
            for passage in doc.passages:
                if (passage.at, passage.text) not in seen_passages:
                    passages.append(passage)
                    seen_passages.add((passage.at, passage.text))
            if existing_meta is None and meta is not None:
                deduped[existing_idx] = (primary_doc, meta, bricks, passages)
        else:
            index_by_key[canonical] = len(deduped)
            deduped.append((doc, meta, [doc.brick], list(doc.passages)))

    return deduped


def kiln_search_result(
    response: KilnSearchResponse,
    query: str,
    search_query: str,
    provider: str = "toxindex",
    model: str = "document-search",
    base_url: str = TOXINDEX_DEFAULT_BASE_URL,
    metadata_by_sha256: Optional[dict[str, KilnPublicationMetadata]] = None,
) -> ResearchResult:
    """Build a :class:`ResearchResult` from a ``POST /tools/document_search`` response.

    Deduplicates results by canonical publication ID (PMID, DOI, PMCID,
    OpenAlex, or SHA-256) and prominently displays resolvable publication IDs
    whenever metadata is available.

    Args:
        response: Parsed search payload.
        query: Original user query.
        search_query: Succinct query actually sent to ToxIndex.
        provider: Provider name to record on the result.
        model: Model name to record on the result.
        base_url: ToxIndex API base URL (recorded as ``provider_instance_url``).
        metadata_by_sha256: Optional mapping from document SHA-256 to resolved
            :class:`KilnPublicationMetadata`.

    Returns:
        A formatted research result with deduplicated sources, resolvable IDs,
        ranked passages, citations, and provenance metadata.
    """
    meta_map = metadata_by_sha256 or {}
    deduped = _deduplicate_kiln_documents(response.documents, meta_map)
    total_passages = sum(len(passages) for _, _, _, passages in deduped)
    bricks_matched = dict(Counter(brick for _, _, bricks, _ in deduped for brick in bricks))
    duplicates_removed = len(response.documents) - len(deduped)
    query_condensed = search_query != _WHITESPACE_RE.sub(" ", query).strip()

    display_title = _truncate_at_word_boundary(search_query, _REPORT_TITLE_QUERY_MAX_CHARS)
    lines: list[str] = [f"# ToxIndex Document Search: {display_title}", ""]

    if query_condensed:
        lines.append(f"**Search query used:** `{search_query}`")
    match_summary = (
        f"**Matches:** {len(deduped)} unique source(s), {total_passages} passage(s)"
        + (f" across {len(bricks_matched)} Kiln brick(s)" if bricks_matched else "")
    )
    if duplicates_removed:
        match_summary += f" ({duplicates_removed} duplicate hit(s) merged)"
    lines.append(match_summary)
    if response.index and response.index.complete is False:
        note = response.index.note or f"building {response.index.building or 'index'}"
        lines.append(f"**Index notice:** Kiln search index is still building ({note}); results may be incomplete.")
    lines.append("")

    if not deduped:
        lines.append(
            "No licensed ToxIndex Kiln documents matched this search query. "
            "Try a shorter, more specific query (2-15 words naming a chemical, "
            "toxicological endpoint, or disease)."
        )
    else:
        for idx, (doc, meta, bricks, passages) in enumerate(deduped, start=1):
            raw_heading = meta.title if meta and meta.title else doc.name
            heading = _WHITESPACE_RE.sub(" ", raw_heading).strip()
            lines.append(f"## {idx}. {heading}")

            if meta and meta.resolvable_ids():
                id_tokens = [f"`{pub_id}`" for pub_id in meta.resolvable_ids()]
                resolved_url = meta.resolvable_url()
                if resolved_url:
                    id_tokens.append(resolved_url)
                lines.append(f"**Publication IDs:** {' | '.join(id_tokens)}")
            elif meta and meta.url:
                lines.append(f"**Source URL:** {meta.url}")

            if meta and (meta.resolvable_ids() or meta.url):
                bib_parts: list[str] = []
                if meta.first_author:
                    bib_parts.append(f"**First author:** {meta.first_author}")
                if meta.publication_year:
                    bib_parts.append(f"**Year:** {meta.publication_year}")
                if meta.venue_name:
                    label = "**Source domain:**" if not meta.resolvable_ids() and not meta.first_author else "**Venue:**"
                    bib_parts.append(f"{label} {meta.venue_name}")
                if meta.is_retracted:
                    bib_parts.append("**Status:** RETRACTED")
                if bib_parts:
                    lines.append(" | ".join(bib_parts))

            brick_list = ", ".join(f"`{b}`" for b in bricks)
            prov_parts = [f"**Kiln brick(s):** {brick_list}", f"**Document ID:** `{doc.id}`"]
            if doc.media_type:
                prov_parts.append(f"**Type:** `{doc.media_type}`")
            if doc.sha256:
                prov_parts.append(f"**SHA-256:** `{doc.sha256[:12]}`")
            lines.append(" | ".join(prov_parts))
            lines.append("")

            for passage in passages:
                lines.append(f"- **Passage (offset {passage.at}):**")
                lines.append(_quote_passage(passage.text))
                lines.append("")

    run_metadata: dict[str, Any] = {
        "search_query": search_query,
        "query_condensed": query_condensed,
        "document_count": len(deduped),
        "raw_hit_count": len(response.documents),
        "duplicates_merged": duplicates_removed,
        "passage_count": total_passages,
        "bricks_matched": bricks_matched,
    }
    if response.index and response.index.complete is False:
        run_metadata["index_incomplete"] = True
        if response.index.note:
            run_metadata["index_note"] = response.index.note

    return ResearchResult(
        markdown="\n".join(lines).rstrip(),
        citations=[
            _format_kiln_citation(doc, base_url, meta)
            for doc, meta, _, _ in deduped
        ],
        provider=provider,
        model=model,
        query=query,
        provider_instance_url=base_url.rstrip("/"),
        answer_successful=bool(deduped),
        run_metadata=run_metadata,
    )


class ToxIndexProvider(ResearchProvider):
    """Provider for ToxIndex Kiln document search and Sage conversation retrieval.

    The default model (``document-search``) runs full-text search over licensed
    Kiln document bricks via ``POST /v1/tools/document_search``. Requesting ``--model sage``
    still raises :class:`NotImplementedError` because ToxIndex has no API route
    that submits a question to Sage yet; finished Sage conversations can be
    retrieved by ID via :meth:`retrieve_conversation`.

    >>> ToxIndexProvider.credential_env_var
    'TOXINDEX_API_KEY'
    >>> provider = ToxIndexProvider(ProviderConfig(name="toxindex", api_key="k"))
    >>> provider.is_available()
    True
    >>> provider.model
    'document-search'
    >>> provider.base_url
    'https://platform.toxindex.com/v1'
    """

    credential_label = "ToxIndex"
    credential_env_var = TOXINDEX_API_KEY_VAR
    timeout_meaning = (
        "the timeout on each HTTP request to the ToxIndex API "
        f"(default {TOXINDEX_DEFAULT_TIMEOUT} s)"
    )

    def __init__(self, config: ProviderConfig, params: Optional[ToxIndexParams] = None):
        """Initialize the provider.

        Args:
            config: Provider configuration; ``api_key`` is a ToxIndex API key
            params: Optional ToxIndex parameters
        """
        self.params = params or ToxIndexParams()
        super().__init__(config, self.params.model)

    @property
    def base_url(self) -> str:
        """The API root, without a trailing slash."""
        return (self.config.base_url or TOXINDEX_DEFAULT_BASE_URL).rstrip("/")

    def get_default_model(self) -> str:
        """Return ``document-search``, the default live ToxIndex mode."""
        return "document-search"

    @classmethod
    def model_cards(cls) -> ProviderModelCards:
        """Return the model cards describing ToxIndex modes."""
        return create_toxindex_model_cards()

    def is_available(self) -> bool:
        """Available whenever a ToxIndex API key is configured."""
        return bool(self.config.api_key)

    def unavailable_reason(self) -> str:
        """Explain why the provider cannot run when unconfigured."""
        if not self.config.api_key:
            return f"{TOXINDEX_API_KEY_VAR} is not set"
        return TOXINDEX_UNAVAILABLE_MESSAGE

    async def research(self, query: str) -> ResearchResult:
        """Search ToxIndex Kiln documents and format ranked passages as a report.

        Args:
            query: The research question or Markdown research template.

        Returns:
            A :class:`ResearchResult` with matched passages, citations, and
            full report header metadata.

        Raises:
            NotImplementedError: When ``--model sage`` is explicitly requested.
            ProviderNotConfiguredError: When no ToxIndex API key is configured.
            ProviderTimeoutError: When the HTTP request exceeds the configured timeout.
        """
        if self.model == "sage":
            raise NotImplementedError(TOXINDEX_UNAVAILABLE_MESSAGE)
        if not self.is_available():
            raise ProviderNotConfiguredError(self.name, self.unavailable_reason())

        search_query = prepare_search_query(query, self.params.query_char_limit)
        if search_query != _WHITESPACE_RE.sub(" ", query).strip():
            logger.debug(
                "ToxIndex query condensed: %d -> %d chars (%r)",
                len(query),
                len(search_query),
                search_query,
            )

        request_body: dict[str, Any] = {
            "query": search_query,
            "limit": self.params.limit,
        }
        if self.params.bricks:
            request_body["bricks"] = self.params.bricks

        timeout_seconds = self.config.timeout or TOXINDEX_DEFAULT_TIMEOUT
        async with self._client() as client:
            try:
                response = await client.post("/tools/document_search", json=request_body)
            except httpx.TimeoutException as exc:
                logger.error("ToxIndex document search timed out after %ss", timeout_seconds)
                raise ProviderTimeoutError(
                    self.name, f"no response within {timeout_seconds}s ({type(exc).__name__})"
                ) from exc

            self._raise_for_status(response)
            payload = KilnSearchResponse.model_validate(response.json())
            # Best-effort enrichment: failures inside _run_kiln_query log and
            # return empty rows rather than discarding already-retrieved hits.
            metadata_by_sha256 = await self._resolve_publication_metadata(
                client, payload.documents
            )

        logger.info(
            "ToxIndex document search returned %d hit(s) (%d resolved) for query %r",
            len(payload.documents),
            len(metadata_by_sha256),
            search_query,
        )
        return kiln_search_result(
            payload,
            query=query,
            search_query=search_query,
            provider=self.name,
            model=self.model,
            base_url=self.base_url,
            metadata_by_sha256=metadata_by_sha256,
        )

    async def _run_kiln_query(
        self, client: httpx.AsyncClient, sql: str
    ) -> list[dict[str, Any]]:
        """Execute a best-effort read-only SQL query via ``POST /tools/kiln_query``.

        This is the single error boundary for optional metadata enrichment:
        transport errors, timeouts, and non-2xx statuses are logged and yield
        no rows rather than discarding the primary search result.
        """
        try:
            response = await client.post("/tools/kiln_query", json={"sql": sql})
        except httpx.HTTPError as exc:
            logger.warning("ToxIndex kiln_query metadata lookup failed (%s): %s", type(exc).__name__, exc)
            return []
        if not response.is_success:
            logger.warning(
                "ToxIndex kiln_query metadata lookup returned %d: %s",
                response.status_code,
                self._error_detail(response),
            )
            return []
        return _parse_ndjson(response.text)

    async def _resolve_literature_metadata(
        self,
        client: httpx.AsyncClient,
        openweb_shas: list[str],
        sha256_by_pmcid: dict[str, list[str]],
    ) -> dict[str, KilnPublicationMetadata]:
        """Resolve ``lit-openweb`` and PMC hits against ``lit_works__work``."""
        resolved: dict[str, KilnPublicationMetadata] = {}
        sha256_by_openalex: dict[str, list[str]] = {}

        openweb_sql = _openweb_lookup_sql(openweb_shas)
        if openweb_sql:
            for row in await self._run_kiln_query(client, openweb_sql):
                oa = row.get("openalex")
                row_sha = row.get("document_sha256")
                if isinstance(oa, str) and _OPENALEX_ID_RE.match(oa) and isinstance(row_sha, str):
                    sha256_by_openalex.setdefault(oa, []).append(row_sha.lower())

        works_sql = _works_lookup_sql(list(sha256_by_openalex), list(sha256_by_pmcid))
        if works_sql:
            for row in await self._run_kiln_query(client, works_sql):
                meta = _works_row_to_metadata(row)
                if meta is None:
                    continue
                if meta.openalex and meta.openalex in sha256_by_openalex:
                    for sha in sha256_by_openalex[meta.openalex]:
                        resolved[sha] = meta
                if meta.pmcid and meta.pmcid.upper() in sha256_by_pmcid:
                    for sha in sha256_by_pmcid[meta.pmcid.upper()]:
                        resolved[sha] = meta

        # Fill basic PMCID metadata for any PMC hits absent from lit_works__work.
        for pmcid, shas in sha256_by_pmcid.items():
            for sha in shas:
                if sha not in resolved:
                    resolved[sha] = KilnPublicationMetadata(pmcid=pmcid)

        return resolved

    async def _resolve_sccs_metadata(
        self, client: httpx.AsyncClient, sccs_shas: list[str]
    ) -> dict[str, KilnPublicationMetadata]:
        """Resolve ``sccs-opinions`` hits against ``sccs_opinions__opinions``."""
        sql = _sccs_lookup_sql(sccs_shas)
        if not sql:
            return {}
        resolved: dict[str, KilnPublicationMetadata] = {}
        for row in await self._run_kiln_query(client, sql):
            mapped = _sccs_row_to_metadata(row)
            if mapped is not None:
                row_sha, meta = mapped
                resolved[row_sha] = meta
        return resolved

    async def _resolve_crawler_metadata(
        self, client: httpx.AsyncClient, crawler_shas_by_brick: dict[str, list[str]]
    ) -> dict[str, KilnPublicationMetadata]:
        """Resolve ``crawler-*`` hits to their original agency URLs."""
        sql = _crawler_lookup_sql(crawler_shas_by_brick)
        if not sql:
            return {}
        resolved: dict[str, KilnPublicationMetadata] = {}
        for row in await self._run_kiln_query(client, sql):
            mapped = _crawler_row_to_metadata(row)
            if mapped is not None:
                row_sha, meta = mapped
                resolved.setdefault(row_sha, meta)
        return resolved

    async def _resolve_publication_metadata(
        self,
        client: httpx.AsyncClient,
        documents: list[KilnDocument],
    ) -> dict[str, KilnPublicationMetadata]:
        """Resolve publication IDs (PMID, PMCID, DOI, OpenAlex) and agency URLs.

        Runs independent metadata lookups concurrently via ``asyncio.gather``:
        ``lit-openweb``/PMC (via ``lit_works__work``), ``sccs-opinions``, and
        ``crawler-*`` bricks. Documents from bricks without a known metadata
        table are left unmapped and fall back cleanly to their Kiln provenance.
        """
        if not documents:
            return {}

        sha256_by_pmcid: dict[str, list[str]] = {}
        openweb_shas: list[str] = []
        sccs_shas: list[str] = []
        crawler_shas_by_brick: dict[str, list[str]] = {}

        for doc in documents:
            sha = doc.sha256.lower()
            if not _HEX_SHA256_RE.match(sha):
                continue
            pmcid = _extract_pmcid_from_name(doc.name)
            if pmcid:
                sha256_by_pmcid.setdefault(pmcid, []).append(sha)
            elif doc.brick == "lit-openweb" and sha not in openweb_shas:
                openweb_shas.append(sha)
            elif doc.brick == "sccs-opinions" and sha not in sccs_shas:
                sccs_shas.append(sha)
            elif _CRAWLER_BRICK_RE.match(doc.brick):
                brick_shas = crawler_shas_by_brick.setdefault(doc.brick, [])
                if sha not in brick_shas:
                    brick_shas.append(sha)

        lit_meta, sccs_meta, crawler_meta = await asyncio.gather(
            self._resolve_literature_metadata(client, openweb_shas, sha256_by_pmcid),
            self._resolve_sccs_metadata(client, sccs_shas),
            self._resolve_crawler_metadata(client, crawler_shas_by_brick),
        )
        # Literature metadata wins on SHA-256 overlap, followed by SCCS, then crawler.
        return {**crawler_meta, **sccs_meta, **lit_meta}

    def _client(self) -> httpx.AsyncClient:
        """Build an HTTP client authenticated with the configured key.

        Raises:
            ValueError: If no key is configured
        """
        if not self.config.api_key:
            raise ValueError(f"{TOXINDEX_API_KEY_VAR} is required to call the ToxIndex API")
        return httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.config.api_key}", **HARNESS_HEADERS},
            timeout=self.config.timeout or TOXINDEX_DEFAULT_TIMEOUT,
        )

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        """Read the API's ``{"error": ...}`` body, or the raw text when it is not one.

        >>> ToxIndexProvider._error_detail(httpx.Response(401, json={"error": "invalid api key"}))
        'invalid api key'
        >>> ToxIndexProvider._error_detail(httpx.Response(400, text='unknown backend ""'))
        'unknown backend ""'
        """
        is_json = response.headers.get("content-type", "").startswith("application/json")
        body = response.json() if is_json else None
        if isinstance(body, dict) and isinstance(body.get("error"), str):
            return body["error"]
        return truncate_detail(response.text, MAX_DETAIL_CHARS)

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Raise a typed error for a failed call.

        Args:
            response: The response to check

        Raises:
            ProviderError: A classified subtype for 401/402/403/429/5xx
            ValueError: For any other failure status
        """
        if response.is_success:
            return
        detail = self._error_detail(response)
        classified = classify_status(self.name, response.status_code, detail)
        if classified is not None:
            raise classified
        raise ValueError(f"ToxIndex API error: {response.status_code} - {detail}")

    async def check_health(self) -> ProviderHealth:
        """Verify the key with ``GET /whoami``.

        Returns:
            Health record for this provider
        """
        if not self.config.api_key:
            return ProviderHealth(
                provider=self.name,
                configured=False,
                reachable=False,
                detail=f"no ToxIndex API key configured (set {TOXINDEX_API_KEY_VAR})",
            )
        async with self._client() as client:
            response = await client.get("/whoami")
        if not response.is_success:
            # Classified for the remedy text only; the record is the result.
            error = self._error_detail(response)
            classified = classify_status(self.name, response.status_code, error)
            detail = classified.diagnosis if classified else f"{response.status_code} {error}"
            return ProviderHealth(provider=self.name, configured=True, reachable=False, detail=detail)
        plan = response.json().get("plan", "unknown")
        return ProviderHealth(
            provider=self.name,
            configured=True,
            reachable=True,
            detail=f"key accepted ({plan} plan); document search available ({_NO_SUBMIT_ROUTE})",
        )

    async def fetch_conversation(self, conversation_id: str) -> SageMessages:
        """Fetch a Sage conversation's history.

        Args:
            conversation_id: Id of a conversation, as shown in the ToxIndex app URL

        Returns:
            The parsed history
        """
        async with self._client() as client:
            response = await client.get(
                _messages_path(conversation_id), params={"backend": SAGE_BACKEND}
            )
        self._raise_for_status(response)
        return SageMessages.model_validate(response.json())

    async def retrieve_conversation(self, conversation_id: str) -> ResearchResult:
        """Turn a finished Sage conversation into a research result.

        Args:
            conversation_id: Id of a conversation, as shown in the ToxIndex app URL

        Returns:
            The research result, citations resolved to the tool calls behind them
        """
        logger.info(f"Retrieving ToxIndex conversation {conversation_id}")
        conversation = await self.fetch_conversation(conversation_id)
        return sage_result(conversation, conversation_id, provider=self.name, model="sage")
