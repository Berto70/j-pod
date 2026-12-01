"""Errors raised when a small-body discovery provider (SkyBoT, MPChecker) fails."""

import requests
from astroquery.exceptions import TimeoutError as AstroqueryTimeoutError

# Exceptions that mean "the provider query for this image failed", as opposed
# to a bug or bad data elsewhere in the pipeline. They are caught ONLY around
# the provider call (see main.pipeline), so the same exception types raised by
# other steps (e.g. a ValueError from WCS handling) still crash the run.
#   - requests.RequestException: HTTP 4xx/5xx, timeouts, refused connections
#     (used by both astroquery's SkyBoT client and our MPChecker client).
#   - AstroqueryTimeoutError: astroquery's own timeout exception.
#   - ValueError: unparsable responses. Astropy's VOTable reader raises
#     ValueError subclasses for HTML error pages, truncated XML and VOTables
#     without a table; the MPChecker parser raises ValueError when the form is
#     rejected or no result rows can be parsed.
#   - KeyError: a response that parsed but lacks the expected columns.
#   - ProviderResponseError: the provider answered (e.g. HTTP 200) but its
#     response reports a failure, such as SkyBoT's QUERY_STATUS=ERROR.


class ProviderResponseError(RuntimeError):
    """The provider replied, but the reply itself reports a failed query."""


PROVIDER_ERRORS = (
    requests.exceptions.RequestException,
    AstroqueryTimeoutError,
    ValueError,
    KeyError,
    ProviderResponseError,
)


class ProviderQueryError(RuntimeError):
    """A provider query failed for one image.

    Carries the original exception (also chained as ``__cause__``) and the
    query parameters, so the failure can be logged and the image re-run.
    """

    def __init__(self, provider: str, cause: BaseException, query: dict):
        self.provider = provider
        self.cause = cause
        self.query = query
        super().__init__(
            f"{provider} query failed: {type(cause).__name__}: {cause}"
        )