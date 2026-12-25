"""Job handle for the Marqov Platform client.

Provides :class:`Job` — a lightweight handle returned after submitting a
quantum job to the platform.  It supports status polling, blocking result
retrieval (with server long-poll + client-side exponential backoff), job
cancellation, and cost introspection.

Observable API contract notes:

  - Status endpoint response: the server returns a fixed set of fields
    (``id``, ``status``, ``backend``, ``created_at``, ``updated_at``,
    ``estimated_cost_usd``, ``result``) and does **NOT** include an
    ``error_message`` field.  On a ``failed`` terminal status the client
    raises :class:`~marqov.platform.errors.JobFailed` with the best
    available message from ``result`` if it contains an ``"error"`` key,
    otherwise a generic message.
  - Server ``wait`` param: the server accepts a ``wait`` query parameter
    (seconds) and caps it at 22 seconds.  Values below 0 are clamped to 0.
  - Terminal states: ``"completed"``, ``"failed"``, ``"cancelled"``,
    ``"dispatch_failed"``.
  - Cancel endpoint: ``POST /api/jobs/{id}/cancel`` exists but accepts only
      signed-in browser sessions; an API key receives
      ``403 api_key_not_supported`` (see :meth:`Job.cancel`).

.. note::
    ``dispatch_failed`` is one of the four terminal states (with ``completed``,
    ``failed``, ``cancelled``) recognised by
    :func:`~marqov.platform._models.is_terminal`.  The :meth:`Job.result`
    polling loop treats both ``failed`` and ``dispatch_failed`` as failures
    (raising :class:`~marqov.platform.errors.JobFailed`).
"""

from __future__ import annotations

import math
import random
import time
from typing import TYPE_CHECKING

from ._models import PlatformResult, is_terminal
from .errors import JobFailed, TransportError

if TYPE_CHECKING:
    from ._transport import Transport

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: The server caps the long-poll wait at 22 seconds.
_SERVER_MAX_WAIT_SECONDS = 22

#: Safety margin (seconds) subtracted from the transport's per-request
#: timeout when computing the ``wait`` param.  This leaves headroom for
#: auth, DB fetch, and network round-trip so the server response arrives
#: before the HTTP request itself times out.
_WAIT_MARGIN_SECONDS = 5

#: Exponential-backoff cap (seconds) between client polls.
_MAX_BACKOFF_SECONDS = 10.0

#: How far :func:`time.monotonic` can lag: about 16 ms on Windows, nanoseconds
#: on Linux and macOS.
_CLOCK_TICK_SECONDS = time.get_clock_info("monotonic").resolution


# ---------------------------------------------------------------------------
# Job
# ---------------------------------------------------------------------------


class Job:
    """Handle for a submitted Marqov Platform job.

    Returned by the client after successfully submitting a job.  Provides
    non-blocking :meth:`status` queries, blocking :meth:`result` retrieval
    (using the server's long-poll ``wait`` parameter), job :meth:`cancel`,
    and :attr:`estimated_cost_usd` introspection.

    Args:
        transport:  Configured :class:`~marqov.platform._transport.Transport`
                    instance used to make API calls.
        job_id:     The UUID string of the submitted job.
        rng:        Optional :class:`random.Random` instance used for jitter
                    in exponential back-off.  Supply a seeded instance to make
                    back-off deterministic in tests.  Defaults to a fresh
                    ``random.Random()``.

    Example::

        job = client.submit(circuit)
        result = job.result(timeout=120.0)
        print(result.counts)
    """

    def __init__(
        self,
        transport: Transport,
        job_id: str,
        *,
        rng: random.Random | None = None,
    ) -> None:
        self._transport = transport
        self._job_id = job_id
        self.rng = rng if rng is not None else random.Random()
        # Cache the last status response to avoid re-fetching for
        # estimated_cost_usd after a terminal poll.
        self._last_status: dict | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def id(self) -> str:
        """The UUID of this job as a plain string.

        Returns:
            The job identifier assigned by the platform at submission time.
        """
        return self._job_id

    def status(self) -> str:
        """Fetch the current job status from the platform.

        Issues a single GET request to the status endpoint with no
        ``wait`` parameter (returns immediately).  The raw status string
        from the server is returned as-is — unknown or future status values
        do **not** raise.

        Returns:
            Raw status string from the server (e.g. ``"pending"``,
            ``"running"``, ``"completed"``, ``"failed"``, ``"cancelled"``,
            ``"dispatch_failed"``).

        Raises:
            :class:`~marqov.platform.errors.MarqovPlatformError`: Any
                non-2xx response that is not retried successfully.
        """
        resp = self._transport.request("GET", f"/api/jobs/{self._job_id}/status")
        self._last_status = resp
        return resp.get("status", "unknown")

    def result(
        self,
        timeout: float = 300.0,
        poll_interval: float = 2.0,
    ) -> PlatformResult:
        """Block until the job reaches a terminal state and return the result.

        Uses the server's ``wait`` long-poll parameter as the primary
        waiting mechanism; each request blocks on the server for up to
        ``wait`` seconds before returning the current (possibly
        non-terminal) status.  Between polls a client-side exponential
        back-off with jitter is applied, capped at
        :data:`_MAX_BACKOFF_SECONDS`.

        Each poll's HTTP timeout is bounded by the remaining budget, and the
        ``wait`` value sent to the server is computed from it::

            request_timeout = min(transport.timeout, remaining_budget)
            wait = min(
                _SERVER_MAX_WAIT_SECONDS,       # 22 s server cap
                remaining_budget,               # seconds left in timeout
                request_timeout - _WAIT_MARGIN_SECONDS,  # per-request headroom
            )

        This guarantees the server-side hold is **strictly less than** the
        HTTP request timeout, so the transport cannot time out before the
        server responds.  The deadline is also passed to the transport, which
        starts no retry and runs no backoff after it, and caps a retry's
        timeout at the time left.  A transport failure raised once the
        deadline has passed is reported as :class:`TimeoutError`.

        Args:
            timeout:       Overall wall-clock deadline in seconds, greater
                           than zero (``math.inf`` waits indefinitely).  If
                           the job has not reached a terminal state within
                           this time a :class:`TimeoutError` is raised.  The
                           job is **not** cancelled server-side on timeout.
            poll_interval: Starting interval (seconds) for client-side
                           exponential back-off between polls, positive and
                           finite.  Doubles each round, capped at
                           :data:`_MAX_BACKOFF_SECONDS`.

        Returns:
            :class:`~marqov.platform._models.PlatformResult` wrapping the
            raw ``result`` field from the server response.

        Raises:
            :class:`~marqov.platform.errors.JobFailed`: The job reached the
                ``failed`` or ``dispatch_failed`` terminal state.  The error
                message is ``"Job <id> failed: <result["error"]>"`` when the
                response carries that key, otherwise a generic message is used (the server's
                ``error_message`` field is **not** returned by the status
                endpoint — see module docstring).
            ValueError: ``timeout`` is not a number greater than zero (NaN
                included), or ``poll_interval`` is not a positive finite
                number.  Nothing is sent.
            :class:`TimeoutError`: The overall ``timeout`` elapsed before the
                job completed, including when a poll in flight at the deadline
                fails with a transport error (chained as ``__cause__``).  The
                job continues running server-side.
            :class:`~marqov.platform.errors.MarqovPlatformError`: Any
                non-2xx transport error, or a transport failure that happens
                before the deadline.

        .. note::
            ``dispatch_failed`` is treated as a ``failed`` terminal state
            (raises :class:`~marqov.platform.errors.JobFailed`); it is one of
            the four states recognised by
            :func:`~marqov.platform._models.is_terminal`.
        """
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0:
            raise ValueError(f"timeout must be a positive number of seconds, got {timeout!r}")
        if (isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float))
                or not 0 < poll_interval < math.inf):
            raise ValueError(
                f"poll_interval must be a positive, finite number of seconds, got {poll_interval!r}"
            )
        deadline = time.monotonic() + timeout
        backoff = poll_interval
        timeout_message = f"Job {self._job_id} did not complete within {timeout}s"

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(timeout_message)

            # Bound this poll by the remaining budget so one hanging request
            # cannot overrun the deadline by a full transport timeout.
            request_timeout = min(self._transport.timeout, remaining)

            # Compute server-side wait: must be < request_timeout (leave
            # _WAIT_MARGIN_SECONDS headroom so the HTTP request does not time
            # out before the server responds).  The server caps the "wait"
            # param at 22 seconds.
            wait_seconds = int(
                min(
                    _SERVER_MAX_WAIT_SECONDS,
                    remaining,
                    request_timeout - _WAIT_MARGIN_SECONDS,
                )
            )
            # Ensure wait is always strictly positive when budget allows
            wait_seconds = max(0, wait_seconds)

            try:
                resp = self._transport.request(
                    "GET",
                    f"/api/jobs/{self._job_id}/status",
                    wait=wait_seconds if wait_seconds > 0 else None,
                    timeout=request_timeout,
                    deadline=deadline,
                )
            except TransportError as exc:
                # A poll cut short by the deadline is a timeout, not a
                # transport fault; one that failed earlier propagates as is.
                # Within a clock tick counts: a sleep up to the deadline can
                # end with the clock still reading just short of it.
                if time.monotonic() >= deadline - _CLOCK_TICK_SECONDS:
                    raise TimeoutError(timeout_message) from exc
                raise
            self._last_status = resp
            raw_status: str = resp.get("status", "unknown")

            if raw_status == "completed":
                return PlatformResult(raw=resp.get("result") or {})

            if raw_status in ("failed", "dispatch_failed"):
                # error_message is NOT returned by the status endpoint
                # (see module docstring).  Best-effort: check if result
                # contains an "error" key; fall back to a generic message.
                result_field = resp.get("result") or {}
                error_msg: str
                if isinstance(result_field, dict) and "error" in result_field:
                    error_msg = f"Job {self._job_id} failed: {result_field['error']}"
                else:
                    error_msg = (
                        f"Job {self._job_id} failed (status={raw_status!r}). "
                        "The server error_message is not returned by the status "
                        "endpoint; check the platform dashboard for details."
                    )
                raise JobFailed(error_msg, code=raw_status)

            if is_terminal(raw_status):
                # e.g. "cancelled" — not an error but not a result either
                raise JobFailed(
                    f"Job {self._job_id} ended with status {raw_status!r} "
                    "(no result produced).",
                    code=raw_status,
                )

            # Non-terminal: apply client-side backoff with jitter before
            # the next poll, but do not sleep past the deadline.
            remaining_after_poll = deadline - time.monotonic()
            if remaining_after_poll <= 0:
                raise TimeoutError(timeout_message)

            jitter = self.rng.uniform(0.0, backoff * 0.25)
            sleep_time = min(backoff + jitter, _MAX_BACKOFF_SECONDS, remaining_after_poll)
            if sleep_time > 0:
                time.sleep(sleep_time)

            # Exponential backoff (doubles each round, capped)
            backoff = min(backoff * 2.0, _MAX_BACKOFF_SECONDS)

    @property
    def estimated_cost_usd(self) -> float | None:
        """Estimated cost in USD from the most recent status response.

        Reads ``estimated_cost_usd`` from the last status response cached by
        :meth:`status` or :meth:`result`.  Returns ``None`` if no status has
        been fetched yet, or if the field was absent / ``null`` in the
        response (e.g. before the job reaches a terminal state or for free
        backends that return ``0.0``).

        Returns:
            Cost estimate in USD, or ``None`` if unavailable.

        .. note::
            ``0.0`` is a valid value for free backends — callers should
            distinguish ``None`` (unknown) from ``0.0`` (known zero cost).
        """
        if self._last_status is None:
            return None
        val = self._last_status.get("estimated_cost_usd")
        if val is None:
            return None
        return float(val)

    def cancel(self) -> None:
        """Request best-effort cancellation of this job.

        Issues a POST to ``/api/jobs/{id}/cancel`` and returns immediately
        without checking the resulting status.  Cancellation is best-effort:
        the server may have already transitioned the job to a terminal state,
        in which case this call is a no-op from the server's perspective.

        The request is sent under the transport's idempotent-write policy: it
        carries an ``Idempotency-Key`` reused across retries, and an ambiguous
        network failure raises rather than replaying the cancel.

        .. warning::
            **Does not work with an API key.**  The hosted cancellation
            endpoint accepts only signed-in browser sessions; an API key
            receives ``403 api_key_not_supported``, raised as
            :class:`~marqov.platform.errors.PermissionTierError`.  Cancel
            from the job page in the Marqov app instead.

        Raises:
            :class:`~marqov.platform.errors.MarqovPlatformError`: If the
                cancel request fails with a non-2xx response.  Callers that
                want truly fire-and-forget behaviour should catch
                :class:`~marqov.platform.errors.MarqovPlatformError`.
        """
        self._transport.request(
            "POST",
            f"/api/jobs/{self._job_id}/cancel",
            idempotent_write=True,
        )
