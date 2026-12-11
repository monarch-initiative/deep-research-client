"""Edison Scientific provider (formerly FutureHouse Falcon).

``edison_client`` is imported where it is used, not at module scope. It pulls
in aviary and litellm -- seconds of imports, and litellm fetches a price list
over the network on import -- and this module is imported just to read the
class's declared credential whenever the CLI lists providers (issue #70).
Tests that substitute the client patch ``edison_client.EdisonClient``.

``edison_client`` is also optional to install: it ships in the ``edison``
extra (``deep-research-client[edison]``), so a base install never pulls in
that stack (issue #92). Without it the provider still loads and says what to
install, rather than failing on an import.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import logging
import mimetypes
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, List, Optional, Sequence, TypedDict, cast
from uuid import UUID

from . import ResearchProvider
from ..exceptions import (
    ProviderNotConfiguredError,
    ProviderNotInstalledError,
    classify_exception,
)
from ..models import (
    ProviderConfig,
    ProviderHealth,
    ResearchArtifact,
    ResearchResult,
    sanitize_artifact_filename,
)
from ..provider_params import FalconParams
from ..model_cards import ProviderModelCards, create_falcon_model_cards
from ..system_prompts import DEFAULT_RESEARCH_SYSTEM_PROMPT

if TYPE_CHECKING:
    from edison_client import EdisonClient
    from edison_client.models.app import PQATaskResponse, TaskResponseVerbose
    from edison_client.models.data_storage_methods import RawFetchResponse

logger = logging.getLogger(__name__)


_DATA_URL_PREFIX = "data:"


class EdisonTaskTimeoutError(TimeoutError):
    """An Edison task did not finish within the provider's timeout.

    Its own type so that only our deadline cancels the task. Since Python 3.10
    ``socket.timeout`` is ``TimeoutError`` too, and a network timeout means we
    lost contact with the job, not that we gave up on it.
    """


#: How long to wait for an Edison task when ``ProviderConfig.timeout`` is unset.
#: Matches edison-client's own ``DEFAULT_AGENT_TIMEOUT``.
DEFAULT_TASK_TIMEOUT_SECONDS = 2400
#: Seconds between status checks. Matches ``EdisonClient.DEFAULT_POLLING_TIME``.
TASK_POLL_INTERVAL_SECONDS = 5
#: What to run to get ``edison_client``, for the sentence saying it is missing.
EDISON_INSTALL_HINT = "pip install 'deep-research-client[edison]'"
type EdisonTaskResponse = PQATaskResponse | TaskResponseVerbose
type EdisonResponse = Sequence[EdisonTaskResponse]


# A PaperQA citation key with its page range, as Edison writes it inline:
# "(decker2025c21orf2mutationspoint pages 1-2)". The title part may hold
# digits (c21orf2), and several keys can share one pair of parentheses.
_PAPERQA_KEY = re.compile(r"\b([a-z]+\d{4}[a-z0-9]*\s+pages?\s+\d+(?:-\d+)?)", re.IGNORECASE)
# A bracketed reference such as [PMID:12345678], but not the text of a
# markdown link, "[Studies published in 2024](https://...)".
_BRACKETED_REF = re.compile(r"\[([^\]]+)\](?!\()")
_URL = re.compile(r"https?://[^\s)\]>]+")
# Punctuation that ends the sentence around a URL rather than the URL itself.
_URL_TRAILING_PUNCTUATION = ".,;:"
# The "1. " that numbers an entry in Edison's reference list.
_REFERENCE_NUMBER = re.compile(r"^\d+\.\s+")


def _split_reference_list(references: str) -> list[str]:
    """Split Edison's reference list into one entry per cited source.

    Edison returns the list as one string of numbered entries separated by
    blank lines. The numbering is dropped; the rest of each entry is kept.

    Args:
        references: The ``references`` text of an Edison answer.

    Returns:
        The entries, in order, without their numbers.

    >>> _split_reference_list(
    ...     "1. (smith2020a pages 1-2): Smith. A. doi:10.1/a.\\n\\n"
    ...     "2. (jones2021b pages 3-4): Jones. B. doi:10.1/b."
    ... )
    ['(smith2020a pages 1-2): Smith. A. doi:10.1/a.', '(jones2021b pages 3-4): Jones. B. doi:10.1/b.']
    >>> _split_reference_list("")
    []
    """
    entries = (_REFERENCE_NUMBER.sub("", block.strip()) for block in re.split(r"\n\s*\n", references))
    return [entry for entry in entries if entry]


def _citations_in_text(report_text: str) -> list[str]:
    """Find the citations a report makes in its own text.

    Picks up PaperQA keys with page ranges, bracketed identifiers, and URLs,
    in that order, each once.

    Args:
        report_text: The report's markdown.

    Returns:
        The citations, without duplicates.

    >>> _citations_in_text(
    ...     "Cilia (decker2025c21orf2mutationspoint pages 1-2, stadler2024thec pages 1-2). "
    ...     "[Studies from 2024](https://doi.org/10.1/x) and [PMID:123]; "
    ...     "see https://doi.org/10.1/x, too."
    ... )
    ['decker2025c21orf2mutationspoint pages 1-2', 'stadler2024thec pages 1-2', 'PMID:123', 'https://doi.org/10.1/x']
    """
    urls = [url.rstrip(_URL_TRAILING_PUNCTUATION) for url in _URL.findall(report_text)]
    found = _PAPERQA_KEY.findall(report_text) + _BRACKETED_REF.findall(report_text) + urls
    return list(dict.fromkeys(citation.strip() for citation in found if citation.strip()))


def edison_client_installed() -> bool:
    """Whether the optional ``edison_client`` package can be imported.

    Asks the import system where the package is rather than importing it, so
    the answer costs nothing even where the package is installed.

    Returns:
        True when ``edison_client`` is installed

    >>> isinstance(edison_client_installed(), bool)
    True
    """
    return importlib.util.find_spec("edison_client") is not None


def _without_echoed_question(formatted_answer: str, query: str | None) -> str:
    r"""Drop the question paper-qa restates at the top of its formatted answer.

    paper-qa builds ``formatted_answer`` as ``f"Question: {question}\n\n{answer}"``
    plus references. The question is the whole prompt we sent, which the
    report already carries under ``## Question``, so keeping the echo put every
    templated prompt in the file twice -- and on a failed run, where the answer
    is one paragraph, the echo was most of the file (issue #52).

    Removed only on an exact match with what was sent. Anything else is left
    alone, so a change to Edison's format costs a duplicate, never the answer.

    Args:
        formatted_answer: Edison's formatted answer.
        query: The query the task was sent with.

    Returns:
        The answer and its references, without the restated question.

    >>> _without_echoed_question("Question: Why?\n\nBecause.\n\nReferences\n\n1. X", "Why?")
    'Because.\n\nReferences\n\n1. X'
    >>> _without_echoed_question("Question: Why not?\n\nBecause.", "Why?")
    'Question: Why not?\n\nBecause.'
    >>> _without_echoed_question("Because.", None)
    'Because.'
    """
    if query is None:
        return formatted_answer
    echo = f"Question: {query}\n\n"
    if formatted_answer.startswith(echo):
        return formatted_answer[len(echo):]
    if formatted_answer.startswith("Question: "):
        # The shape is there but the text differs -- whitespace normalised
        # upstream, say. Left alone, as documented, but visible under -v so a
        # returning duplicate can be traced to this rather than rediscovered.
        logger.debug(
            "Edison's answer restates a question that does not match the query "
            "sent, so it was kept; the report will show the prompt twice"
        )
    return formatted_answer


class _ImageMessageGroup(TypedDict):
    """Representative embedded Edison image plus its optional description."""

    url: str
    description: str | None


class FalconProvider(ResearchProvider):
    """Provider for Edison Scientific API (formerly FutureHouse Falcon)."""

    credential_label = "Edison Scientific"
    credential_env_var = "EDISON_API_KEY"
    timeout_meaning = (
        "how long to wait for the Edison task before cancelling it and raising "
        f"EdisonTaskTimeoutError (default {DEFAULT_TASK_TIMEOUT_SECONDS} s)"
    )

    def __init__(self, config: ProviderConfig, params: Optional[FalconParams] = None):
        """Initialize Falcon provider."""
        self.params = params or FalconParams()
        super().__init__(config, self.params.model)

        logger.debug(f"Initializing Falcon provider with model: {self.model}")
        if config.api_key:
            key_preview = config.api_key[:8] + "..." if len(config.api_key) > 8 else "***"
            logger.debug(f"API key configured (starts with: {key_preview})")

    def get_default_model(self) -> str:
        """Get default model."""
        return "Edison Scientific Literature"

    def is_available(self) -> bool:
        """Check for both an API key and the optional Edison client package."""
        return super().is_available() and edison_client_installed()

    def unavailable_reason(self) -> str:
        """Say what is missing: the key, the Edison client package, or both.

        Both are named when both are missing, so whoever fixes one is not
        surprised by the other on the next run.

        Returns:
            Human-readable explanation suitable for an error message
        """
        if not self.config.enabled or edison_client_installed():
            return super().unavailable_reason()
        not_installed = (
            "the Edison client is not installed "
            f"(install it with `{EDISON_INSTALL_HINT}`)"
        )
        if self.config.api_key is None:
            return f"{super().unavailable_reason()}; {not_installed}"
        return not_installed

    def require_available(self) -> None:
        """Raise the error that says what is missing, if anything is.

        Raises:
            ProviderNotInstalledError: If ``edison_client`` is not installed.
            ProviderNotConfiguredError: If the provider is disabled or has no key.
        """
        installed = edison_client_installed()
        if installed and super().is_available():
            return
        if self.config.enabled and not installed:
            raise ProviderNotInstalledError(self.name, self.unavailable_reason())
        raise ProviderNotConfiguredError(self.name, self.unavailable_reason())

    @classmethod
    def model_cards(cls) -> ProviderModelCards:
        """Get model cards for Falcon provider."""
        return create_falcon_model_cards()

    async def research(self, query: str) -> ResearchResult:
        """Perform research using Edison Scientific API."""
        logger.info(f"Starting Edison research query (model: {self.model})")
        logger.debug(f"Query: {query[:100]}{'...' if len(query) > 100 else ''}")

        self.require_available()

        from edison_client import EdisonClient, JobNames

        # EdisonClient authenticates in its constructor, so a rejected key
        # fails here rather than on the first call.
        try:
            client = EdisonClient(api_key=self.config.api_key)
        except Exception as e:
            logger.error(f"Edison authentication failed: {e}")
            logger.debug("Error details:", exc_info=True)
            # Only a failure we can explain gets relabelled. A DNS failure, a
            # proxy refusal or an SDK signature change is not an auth problem,
            # and saying so would send the reader after the wrong fix.
            classified = classify_exception(self.name, e)
            if classified is not None:
                raise classified from e
            raise

        # Use custom system prompt or default
        system_prompt = self.params.system_prompt or DEFAULT_RESEARCH_SYSTEM_PROMPT

        # Edison combines system prompt and user query
        full_query = f"{system_prompt}\n\n{query}"

        # Use Edison LITERATURE API for deep research
        task_data = {
            "name": JobNames.LITERATURE,
            "query": full_query
        }

        try:
            logger.debug("Making API request to Edison")
            task_id = client.create_task(task_data)
            logger.info(f"Submitted Edison task {task_id}")
            try:
                task = await self._wait_for_task(client, task_id)
            except (EdisonTaskTimeoutError, KeyboardInterrupt, asyncio.CancelledError):
                # We chose to stop waiting, so stop the job too: otherwise
                # Edison keeps running -- and billing -- it for nobody.
                self._cancel_task(client, task_id)
                raise
            except Exception:
                # We lost track of the job, which is not the same as giving up
                # on it. Over a 40-minute wait one failed status check would
                # otherwise throw away a run that is likely to finish, so leave
                # it running and say how to collect it.
                logger.warning(
                    f"Lost track of Edison task {task_id}; it is still running. "
                    f"Collect it later with: deep-research-client edison-trajectory {task_id}"
                )
                raise
            response = self._coerce_response([task])
            logger.info("Edison API request completed successfully")
            return self._result_from_response(client, response, query, task_id=task_id)
        except Exception as e:
            logger.error(f"Edison API request failed: {e}")
            logger.debug("Error details:", exc_info=True)
            # edison_client retries internally, so a 402/401/403 arrives looking
            # like a timeout. Name it before it reaches the caller.
            classified = classify_exception(self.name, e)
            if classified is not None:
                logger.error(classified.actionable_message())
                raise classified from e
            raise
        finally:
            # A long-lived caller doing repeated runs would otherwise leak a
            # session per run, including on the failure path.
            client.close()

    async def _wait_for_task(self, client: EdisonClient, task_id: str) -> TaskResponseVerbose:
        """Poll an Edison task until it reaches a terminal state.

        edison-client's ``run_tasks_until_done`` submits and waits in one call,
        never hands back the task id, and on timeout returns the unfinished task
        instead of raising. Waiting here keeps the id in hand for cancelling.

        Args:
            client: The Edison client that submitted the task.
            task_id: The id ``create_task`` returned.

        Returns:
            The finished task as a verbose response.

        Raises:
            EdisonTaskTimeoutError: When the task is still running after the timeout.
        """
        from edison_client.models.rest import ExecutionStatus

        # The SDK is synchronous. Each call runs in a worker thread so that
        # other providers running alongside this one are not held up.
        timeout = self.config.timeout or DEFAULT_TASK_TIMEOUT_SECONDS
        deadline = time.monotonic() + timeout
        while True:
            status = (await asyncio.to_thread(client.get_task, task_id, lite=True)).status
            if ExecutionStatus(status).is_terminal_state():
                break
            if time.monotonic() >= deadline:
                raise EdisonTaskTimeoutError(f"Edison task {task_id} did not finish within {timeout}s")
            await asyncio.sleep(TASK_POLL_INTERVAL_SECONDS)
        return cast("TaskResponseVerbose", await asyncio.to_thread(client.get_task, task_id, verbose=True))

    def _cancel_task(self, client: EdisonClient, task_id: str) -> None:
        """Ask Edison to stop a task we are no longer waiting for.

        Synchronous on purpose, unlike the polling: it runs while a
        cancellation is propagating, when awaiting anything would be cut short.

        Called while another exception is propagating, so a failure to cancel
        is logged rather than raised: raising here would replace the reason the
        wait ended with a less useful one.

        Args:
            client: The Edison client that submitted the task.
            task_id: The task to cancel.
        """
        try:
            cancelled = client.cancel_task(task_id)
        except Exception as e:
            logger.warning(
                f"Could not cancel Edison task {task_id}; it may still be running and billing: {e}"
            )
            return
        if cancelled:
            logger.warning(f"Cancelled Edison task {task_id}")
        else:
            # cancel_task returns False when the task was not in progress,
            # e.g. still queued or already finished.
            logger.warning(f"Edison task {task_id} was not cancelled; check it on the Edison dashboard")

    async def check_health(self) -> ProviderHealth:
        """Probe Edison with a cheap authenticated call.

        Lists a single trajectory rather than submitting work. This proves the
        key is accepted; it cannot prove the account has credits, because
        Edison only charges -- and only returns ``402`` -- when a task is
        submitted. A numeric balance has to come from the Edison dashboard.

        Returns:
            Health record for this provider
        """
        if not self.is_available():
            return ProviderHealth(
                provider=self.name,
                configured=False,
                reachable=False,
                detail=self.unavailable_reason(),
            )

        from edison_client import EdisonClient

        client = None
        try:
            # EdisonClient authenticates in its constructor, so a bad key fails
            # here rather than on the first call.
            client = await asyncio.to_thread(EdisonClient, api_key=self.config.api_key)
            await asyncio.to_thread(client.get_tasks, limit=1)
        except Exception as e:
            classified = classify_exception(self.name, e)
            # The report line already names the provider, and already is the
            # health check being suggested, so use the bare diagnosis.
            detail = classified.diagnosis if classified else str(e)
            logger.debug("Edison health probe failed:", exc_info=True)
            return ProviderHealth(
                provider=self.name, configured=True, reachable=False, detail=detail
            )
        finally:
            if client is not None:
                client.close()
        return ProviderHealth(
            provider=self.name,
            configured=True,
            reachable=True,
            detail="credentials accepted (credit balance not exposed by the API)",
        )

    def retrieve_trajectory(self, trajectory_id: str) -> ResearchResult:
        """Retrieve an existing Edison trajectory and preserve its artifacts."""
        self.require_available()

        from edison_client import EdisonClient

        client = EdisonClient(api_key=self.config.api_key)
        logger.info(f"Retrieving Edison trajectory {trajectory_id}")
        try:
            response = self._coerce_response([client.get_task(task_id=trajectory_id, verbose=True)])
            query = response[0].query or f"Edison trajectory {trajectory_id}"
            result = self._result_from_response(client, response, query, task_id=trajectory_id)
        finally:
            client.close()
        # trajectory_id is set by _result_from_response; add only the marker
        # that this report came from a retrieval rather than a fresh run.
        result.provider_config = {
            **(result.provider_config or {}),
            "retrieval_mode": "edison_trajectory",
        }
        return result

    def _result_from_response(
        self,
        client: EdisonClient,
        response: EdisonResponse,
        query: str,
        task_id: Optional[str] = None,
    ) -> ResearchResult:
        """Build a research result from an Edison verbose response.

        Args:
            client: The Edison client, used to fetch artifacts.
            response: The validated Edison response.
            query: The original research question.
            task_id: Edison's trajectory/task UUID, when known. This provider's
                durable job handle (issue #50): recorded as the provider-neutral
                ``provider_job_id`` and, for back-compat with the
                ``edison-trajectory`` tooling, under
                ``provider_config["trajectory_id"]``. ``None`` leaves both unset,
                e.g. when a caller hands in a response without its id.
        """
        markdown_content = self._extract_text_content(response)
        logger.debug(f"Extracted markdown content: {len(markdown_content)} characters")

        citations = self._extract_citations(response, markdown_content)
        logger.info(f"Extracted {len(citations)} citations from response")

        artifacts = self._extract_artifacts(client, response)
        logger.info(f"Extracted {len(artifacts)} artifacts from response")

        return ResearchResult(
            markdown=markdown_content,
            citations=citations,
            artifacts=artifacts,
            provider=self.name,
            query=query,
            answer_successful=self._answer_successful(response),
            provider_job_id=task_id,
            provider_config={"trajectory_id": task_id} if task_id else None,
        )

    def _answer_successful(self, response: EdisonResponse) -> Optional[bool]:
        """Read whether Edison's agent says it answered the question.

        paper-qa's ``has_successful_answer`` is True when the agent was sure of
        its answer, False when it was not, and None when it never completed.
        After a finished run, None and False both mean the text is not a
        report -- the case in issue #52, where retrieval found no papers and
        the "answer" explains why there is none.

        A verbose frame that lacks the key entirely says nothing either way,
        so that is None: reading a format change as a failed run would mark
        every report failed.

        The non-verbose ``PQATaskResponse`` is passed through as it is, None
        included, because it cannot draw that distinction: its validator
        assigns ``answer.get("has_successful_answer")`` unconditionally, so a
        missing key and an explicit None arrive identical. Treating that None
        as a failure would be the false alarm the verbose path avoids. Falcon
        requests verbose responses for every run, so this path is reached only
        by a caller handing in a non-verbose response.

        Args:
            response: The validated Edison response.

        Returns:
            True or False when Edison says, None when it does not.
        """
        from edison_client.models.app import TaskResponseVerbose

        task_response = response[0]
        if isinstance(task_response, TaskResponseVerbose):
            answer = self._get_verbose_answer(task_response)
            if "has_successful_answer" not in answer:
                return None
            return answer["has_successful_answer"] is True
        return task_response.has_successful_answer

    def _coerce_response(self, response: Sequence[Any]) -> EdisonResponse:
        """Validate Edison client responses against the shapes this provider supports."""
        from edison_client.models.app import PQATaskResponse, TaskResponseVerbose

        if not response:
            raise ValueError("Unexpected Edison response structure: empty response")

        for task_response in response:
            if not isinstance(task_response, (PQATaskResponse, TaskResponseVerbose)):
                raise ValueError(
                    "Expected PQATaskResponse or TaskResponseVerbose, got "
                    f"{type(task_response)}. This indicates an API change in edison-client."
                )

        return cast(EdisonResponse, response)

    def _extract_text_content(self, response: EdisonResponse) -> str:
        """Extract text content from Edison response.

        Edison returns PQATaskResponse objects for standard calls. With
        verbose=True, it returns TaskResponseVerbose objects and the answer must
        be read from the final environment frame.
        """
        from edison_client.models.app import PQATaskResponse, TaskResponseVerbose

        if not isinstance(response, list) or len(response) == 0:
            raise ValueError(f"Unexpected Edison response structure: {type(response)}")

        task_response = response[0]

        if isinstance(task_response, TaskResponseVerbose):
            answer = self._get_verbose_answer(task_response)
            if formatted_answer := answer.get("formatted_answer"):
                return _without_echoed_question(str(formatted_answer), task_response.query)
            if plain_answer := answer.get("answer"):
                return str(plain_answer)
            raise ValueError(
                f"Verbose Edison response has no answer. Status: {task_response.status}"
            )

        if not isinstance(task_response, PQATaskResponse):
            raise ValueError(
                f"Expected PQATaskResponse or TaskResponseVerbose, got {type(task_response)}. "
                f"This indicates an API change in edison-client."
            )

        # Prefer formatted_answer as it includes references
        if task_response.formatted_answer:
            return _without_echoed_question(task_response.formatted_answer, task_response.query)
        elif task_response.answer:
            return task_response.answer
        else:
            raise ValueError(
                f"PQATaskResponse has no answer. Status: {task_response.status}, "
                f"has_successful_answer: {task_response.has_successful_answer}"
            )

    def _get_verbose_answer(self, response: TaskResponseVerbose) -> dict[str, Any]:
        """Extract the answer object from a verbose Edison response."""
        environment_frame = response.environment_frame or {}
        state = environment_frame.get("state", {})
        nested_state = state.get("state", {})

        response_answer = (
            nested_state
            .get("response", {})
            .get("answer", {})
        )
        if isinstance(response_answer, dict):
            return response_answer

        direct_answer = nested_state.get("answer")
        if isinstance(direct_answer, str):
            return {"answer": direct_answer}

        return {}

    def _extract_citations(self, response: EdisonResponse, report_text: str) -> List[str]:
        """Extract citations from an Edison response.

        A verbose response carries Edison's own reference list, one entry per
        cited source with its authors, title and DOI; that is used when present.
        Otherwise the citations are read from the report text.

        Args:
            response: The validated Edison response.
            report_text: The report's markdown, scanned when there is no list.

        Returns:
            The citations, without duplicates.
        """
        from edison_client.models.app import TaskResponseVerbose

        if response and isinstance(response[0], TaskResponseVerbose):
            references = self._get_verbose_answer(response[0]).get("references")
            if isinstance(references, str) and (entries := _split_reference_list(references)):
                return list(dict.fromkeys(entries))
        return _citations_in_text(report_text)

    def _extract_artifacts(self, client: Any, response: EdisonResponse) -> list[ResearchArtifact]:
        """Fetch artifacts listed in the final Edison environment frame."""
        from edison_client.models.app import TaskResponseVerbose

        if not response:
            return []

        task_response = response[0]
        if not isinstance(task_response, TaskResponseVerbose):
            return []

        output_data = self._extract_output_data(task_response.environment_frame or {})
        artifacts = self._extract_answer_artifacts(task_response)
        artifacts.extend(
            self._extract_message_image_artifacts(
                task_response,
                used_filenames={artifact.filename for artifact in artifacts},
            )
        )
        used_storage_ids: set[str] = set()
        used_filenames: set[str] = {artifact.filename for artifact in artifacts}

        for item in output_data:
            storage_id = self._get_data_storage_id(item)
            if storage_id is None:
                continue
            if str(storage_id) in used_storage_ids:
                continue
            used_storage_ids.add(str(storage_id))

            fetched = client.fetch_data_from_storage(data_storage_id=storage_id)
            for artifact in self._artifacts_from_fetch_response(
                fetched,
                source_item=item,
                storage_id=storage_id,
                used_filenames=used_filenames,
            ):
                artifacts.append(artifact)

        return artifacts

    def _extract_message_image_artifacts(
        self,
        response: TaskResponseVerbose,
        used_filenames: set[str],
    ) -> list[ResearchArtifact]:
        """Extract one representative image from each verbose Edison image message."""
        if self.params.max_embedded_images == 0:
            return []

        # Only the agent-state message history is needed for embedded images.
        payload = {"agent_state": response.agent_state}
        artifacts: list[ResearchArtifact] = []
        seen_urls: set[str] = set()

        for image_group in self._walk_image_message_groups(payload):
            image_url = image_group["url"]
            if image_url in seen_urls:
                continue
            seen_urls.add(image_url)

            artifact = self._artifact_from_data_url(
                image_url,
                used_filenames=used_filenames,
                index=len(artifacts) + 1,
                description=image_group["description"],
            )
            if artifact is not None:
                artifacts.append(artifact)
                if len(artifacts) >= self.params.max_embedded_images:
                    logger.info(
                        "Reached Falcon embedded image limit (%s); skipping remaining embedded images",
                        self.params.max_embedded_images,
                    )
                    break

        return artifacts

    def _walk_image_message_groups(self, value: Any) -> Iterable[_ImageMessageGroup]:
        """Yield one representative image and description per nested message content block."""
        if isinstance(value, dict):
            content = value.get("content")
            if isinstance(content, list):
                image_urls = [
                    item.get("image_url", {}).get("url")
                    for item in content
                    if isinstance(item, dict)
                    and isinstance(item.get("image_url"), dict)
                    and isinstance(item["image_url"].get("url"), str)
                    and item["image_url"]["url"].startswith(f"{_DATA_URL_PREFIX}image/")
                ]
                if image_urls:
                    yield {
                        "url": image_urls[0],
                        "description": self._image_description_from_content(content),
                    }

            for nested_value in value.values():
                yield from self._walk_image_message_groups(nested_value)
            return

        if isinstance(value, list):
            for nested_value in value:
                yield from self._walk_image_message_groups(nested_value)

    def _image_description_from_content(self, content: list[Any]) -> str | None:
        """Build a concise artifact description from Edison message text content."""
        text_items = [
            item.get("text", "").strip()
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        for text in text_items:
            if not text or text.startswith("Retrieved "):
                continue
            condensed = " ".join(text.split())
            return condensed[:160]
        return None

    def _artifact_from_data_url(
        self,
        data_url: str,
        used_filenames: set[str],
        index: int,
        description: str | None = None,
    ) -> ResearchArtifact | None:
        """Convert a base64 data URL into a research artifact."""
        if not data_url.startswith(_DATA_URL_PREFIX) or ";base64," not in data_url:
            return None

        header, payload = data_url[len(_DATA_URL_PREFIX):].split(",", 1)
        if not header.endswith(";base64"):
            return None

        media_type = header.removesuffix(";base64") or None
        if not media_type or not media_type.startswith("image/"):
            return None

        filename = self._artifact_filename(
            f"image-{index}{self._artifact_extension_for_media_type(media_type)}",
            used_filenames,
        )
        return ResearchArtifact(
            filename=filename,
            content_base64="".join(payload.split()),
            media_type=media_type,
            source="edison_message_content",
            description=description or f"Edison image artifact {index}",
        )

    def _artifact_extension_for_media_type(self, media_type: str) -> str:
        """Return a filename extension suitable for a MIME type."""
        extension = mimetypes.guess_extension(media_type)
        if extension is not None:
            return extension
        if media_type == "image/svg+xml":
            return ".svg"
        return ".bin"

    def _extract_answer_artifacts(
        self,
        response: TaskResponseVerbose,
    ) -> list[ResearchArtifact]:
        """Extract artifacts embedded directly in a verbose Edison answer."""
        answer = self._get_verbose_answer(response)
        raw_artifacts = answer.get("artifacts")
        if not isinstance(raw_artifacts, dict):
            return []

        artifacts: list[ResearchArtifact] = []
        used_filenames: set[str] = set()
        for raw_name, raw_content in raw_artifacts.items():
            artifact = self._artifact_from_answer_value(
                raw_name=str(raw_name),
                raw_content=raw_content,
                used_filenames=used_filenames,
            )
            if artifact is not None:
                artifacts.append(artifact)

        return artifacts

    def _artifact_from_answer_value(
        self,
        raw_name: str,
        raw_content: Any,
        used_filenames: set[str],
    ) -> ResearchArtifact | None:
        """Convert an Edison answer artifact value into a research artifact."""
        if isinstance(raw_content, dict) and isinstance(raw_content.get("content_base64"), str):
            filename = self._artifact_filename(
                raw_content.get("filename") or raw_name,
                used_filenames,
            )
            return ResearchArtifact(
                filename=filename,
                content_base64=raw_content["content_base64"],
                media_type=raw_content.get("media_type") or mimetypes.guess_type(filename)[0],
                source="edison_answer_artifacts",
                description=raw_content.get("description") or f"Edison artifact {raw_name}",
            )

        if isinstance(raw_content, str):
            filename = self._filename_with_default_suffix(raw_name, ".md")
            filename = self._artifact_filename(filename, used_filenames)
            media_type = "text/markdown"
            content = raw_content.encode("utf-8")
        elif raw_content is None:
            return None
        else:
            filename = self._filename_with_default_suffix(raw_name, ".json")
            filename = self._artifact_filename(filename, used_filenames)
            media_type = "application/json"
            content = json.dumps(raw_content, indent=2, sort_keys=True).encode("utf-8")

        return ResearchArtifact(
            filename=filename,
            content_base64=base64.b64encode(content).decode("ascii"),
            media_type=media_type,
            source="edison_answer_artifacts",
            description=f"Edison artifact {raw_name}",
        )

    def _extract_output_data(self, environment_frame: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract Edison output_data entries from an environment frame."""
        direct_output_data = (
            environment_frame
            .get("state", {})
            .get("info", {})
            .get("output_data")
        )
        if isinstance(direct_output_data, list):
            return [item for item in direct_output_data if isinstance(item, dict)]

        output_data: list[dict[str, Any]] = []
        for value in self._walk_values(environment_frame):
            if isinstance(value, dict) and isinstance(value.get("output_data"), list):
                output_data.extend(
                    item for item in value["output_data"] if isinstance(item, dict)
                )

        return output_data

    def _walk_values(self, value: Any) -> Iterable[Any]:
        """Yield nested dict and list values."""
        yield value
        if isinstance(value, dict):
            for nested_value in value.values():
                yield from self._walk_values(nested_value)
        elif isinstance(value, list):
            for nested_value in value:
                yield from self._walk_values(nested_value)

    def _get_data_storage_id(self, item: dict[str, Any]) -> UUID | None:
        """Extract a data-storage UUID from an Edison output_data item.

        An id that is not a UUID is skipped with a warning rather than raised.
        By the time artifacts are extracted the run has finished and been
        paid for, so one unreadable artifact must not cost the answer and the
        other artifacts. edison-client 0.16 accepts short string aliases here
        too (issue #85); once we are on it, such an id can be passed through.

        Args:
            item: One entry of a task's ``output_data``.

        Returns:
            The storage UUID, or None when the item has no usable id.
        """
        raw_id = item.get("entry_id") or item.get("data_storage_id") or item.get("id")
        if raw_id is None:
            logger.debug(f"Skipping Edison artifact without entry_id: {item}")
            return None

        id_text = str(raw_id).removeprefix("data_entry:")
        try:
            return UUID(id_text)
        except ValueError:
            logger.warning(f"Skipping Edison artifact whose storage id is not a UUID: {item}")
            return None

    def _artifacts_from_fetch_response(
        self,
        fetched: RawFetchResponse | Path | list[Path] | None,
        source_item: dict[str, Any],
        storage_id: UUID,
        used_filenames: set[str],
    ) -> list[ResearchArtifact]:
        """Convert an Edison data-storage fetch result into research artifacts."""
        from edison_client.models.data_storage_methods import RawFetchResponse

        if fetched is None:
            return []

        if isinstance(fetched, RawFetchResponse):
            filename = self._artifact_filename(
                fetched.filename or source_item.get("file_path") or fetched.entry_name,
                used_filenames,
            )
            content = fetched.content.encode("utf-8")
            return [
                self._make_artifact(
                    filename=filename,
                    content=content,
                    source_item=source_item,
                    storage_id=storage_id,
                )
            ]

        if isinstance(fetched, list):
            artifacts: list[ResearchArtifact] = []
            for path in fetched:
                artifacts.extend(
                    self._artifacts_from_path(path, source_item, storage_id, used_filenames)
                )
            return artifacts

        return self._artifacts_from_path(fetched, source_item, storage_id, used_filenames)

    def _artifacts_from_path(
        self,
        path: Path,
        source_item: dict[str, Any],
        storage_id: UUID,
        used_filenames: set[str],
    ) -> list[ResearchArtifact]:
        """Convert a downloaded file or directory into research artifacts."""
        if path.is_dir():
            artifacts: list[ResearchArtifact] = []
            for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
                relative_name = file_path.relative_to(path).as_posix()
                filename = self._artifact_filename(relative_name, used_filenames)
                artifacts.append(
                    self._make_artifact(
                        filename=filename,
                        content=file_path.read_bytes(),
                        source_item=source_item,
                        storage_id=storage_id,
                    )
                )
            return artifacts

        filename = self._artifact_filename(path.name, used_filenames)
        return [
            self._make_artifact(
                filename=filename,
                content=path.read_bytes(),
                source_item=source_item,
                storage_id=storage_id,
            )
        ]

    def _artifact_filename(self, raw_name: Any, used_filenames: set[str]) -> str:
        """Return a stable, unique filename for a fetched artifact."""
        filename = sanitize_artifact_filename(str(raw_name or "artifact"))
        if not filename or filename in {".", ".."}:
            filename = "artifact"

        candidate = filename
        suffix = Path(filename).suffix
        stem = Path(filename).stem or "artifact"
        counter = 2
        while candidate in used_filenames:
            candidate = f"{stem}-{counter}{suffix}"
            counter += 1

        used_filenames.add(candidate)
        return candidate

    def _filename_with_default_suffix(self, raw_name: str, suffix: str) -> str:
        """Add a suffix to an artifact name if Edison did not provide one."""
        path = Path(raw_name)
        if path.suffix:
            return raw_name
        return f"{raw_name}{suffix}"

    def _make_artifact(
        self,
        filename: str,
        content: bytes,
        source_item: dict[str, Any],
        storage_id: UUID,
    ) -> ResearchArtifact:
        """Build a ResearchArtifact from fetched bytes."""
        media_type = mimetypes.guess_type(filename)[0]
        return ResearchArtifact(
            filename=filename,
            content_base64=base64.b64encode(content).decode("ascii"),
            media_type=media_type,
            source="edison_output_data",
            data_storage_id=str(storage_id),
            description=source_item.get("name") or source_item.get("description"),
        )
