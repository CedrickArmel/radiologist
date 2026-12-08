# MIT License
#
# Copyright (c) 2026 @CedrickArmel
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""A rank-aware logger adapter for distributed training runs."""

import logging
from typing import Any, Mapping, MutableMapping, Optional, Tuple

from lightning_utilities.core.rank_zero import rank_prefixed_message
from lightning_utilities.core.rank_zero import (  # type: ignore[import-untyped]
    rank_zero_only as _rank_zero_only,
)


class RankedLogger(logging.LoggerAdapter):
    """Logger adapter that prefixes messages with the distributed process rank.

    Args:
        name: Logger name.
        rank_zero_only: When True, only rank-0 messages are emitted.
        extra: Additional context merged into every log record.
    """

    def __init__(
        self,
        name: str = __name__,
        rank_zero_only: bool = False,
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        """Initialize the rank-aware logger adapter.

        Args:
            name: Logger name.
            rank_zero_only: When True, only rank-0 messages are emitted.
            extra: Additional context merged into every log record.
        """
        logger = logging.getLogger(name)
        super().__init__(logger, extra or {})
        self._rank_zero_only = rank_zero_only

    def log(  # type: ignore[override]
        self,
        level: int,
        msg: object,
        rank: int | None = None,
        *args: object,
        **kwargs: object,
    ) -> None:
        """Log ``msg`` at ``level``, filtering by process rank.

        Args:
            level: Numeric logging level (e.g. ``logging.INFO``).
            msg: Message to log.
            rank: Restrict emission to this process rank. Defaults to the
                current rank when not provided.
            *args: Positional arguments forwarded to the underlying logger.
            **kwargs: Keyword arguments forwarded to the underlying logger.
        """
        if self.isEnabledFor(level):
            msg, kwargs = self.process(str(msg), dict(kwargs))  # type: ignore[arg-type,assignment]
            current_rank = getattr(_rank_zero_only, "rank", 0)
            msg = rank_prefixed_message(msg, current_rank)
            rank = current_rank if rank is None else rank
            rank = 0 if self._rank_zero_only else rank

            if (current_rank != 0 and self._rank_zero_only) or (current_rank != rank):
                return

            self.logger.log(level, msg, *args, **kwargs)

    def process(
        self, msg: str, kwargs: MutableMapping[str, Any]
    ) -> Tuple[str, MutableMapping[str, Any]]:
        """Merge adapter ``extra`` context into ``kwargs`` before logging.

        Args:
            msg: Message to log.
            kwargs: Keyword arguments passed to the logging call.

        Returns:
            The ``(msg, kwargs)`` pair as processed by the parent adapter.
        """
        return super().process(msg, kwargs)
