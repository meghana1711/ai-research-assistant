import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import wraps
from time import perf_counter
from typing import ParamSpec, TypeVar
from uuid import uuid4

from ai_research_assistant.core.config import (
    LOG_LEVEL,
)

P = ParamSpec("P")
T = TypeVar("T")

request_id_var: ContextVar[str | None] = ContextVar(
    "request_id",
    default=None,
)

pipeline_var: ContextVar[str | None] = ContextVar(
    "pipeline",
    default=None,
)


class JsonFormatter(logging.Formatter):
    def format(
        self,
        record: logging.LogRecord,
    ) -> str:

        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=UTC,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(
                record,
                "request_id",
                request_id_var.get(),
            ),
            "pipeline": getattr(
                record,
                "pipeline_name",
                pipeline_var.get(),
            ),
            "details": getattr(
                record,
                "event_fields",
                {},
            ),
        }

        if record.exc_info:
            exception_type = record.exc_info[0]

            if exception_type is not None:
                payload["exception_type"] = exception_type.__name__

            if LOG_LEVEL == "DEBUG":
                payload["traceback"] = self.formatException(record.exc_info)

        return json.dumps(
            payload,
            default=str,
        )


def configure_logging() -> None:

    app_logger = logging.getLogger("ai_research_assistant")

    app_logger.setLevel(LOG_LEVEL)

    if not any(
        isinstance(handler.formatter, JsonFormatter) for handler in app_logger.handlers
    ):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())

        app_logger.addHandler(handler)

    app_logger.propagate = False


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    exc_info: bool = False,
    **fields,
) -> None:

    logger.log(
        level,
        event,
        exc_info=exc_info,
        extra={
            "request_id": request_id_var.get(),
            "pipeline_name": pipeline_var.get(),
            "event_fields": fields,
        },
    )


@contextmanager
def observe_stage(
    logger: logging.Logger,
    stage: str,
) -> Iterator[None]:

    started = perf_counter()

    try:
        yield

    except Exception as exc:
        log_event(
            logger,
            "stage_failed",
            level=logging.ERROR,
            stage=stage,
            duration_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
            exception_type=type(exc).__name__,
        )

        raise

    else:
        log_event(
            logger,
            "stage_completed",
            stage=stage,
            duration_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
        )


def observe_pipeline(
    pipeline_name: str,
) -> Callable[[Callable[P, T]], Callable[P, T]]:

    def decorator(
        function: Callable[P, T],
    ) -> Callable[P, T]:

        logger = logging.getLogger(function.__module__)

        @wraps(function)
        def wrapper(
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> T:

            request_token = request_id_var.set(uuid4().hex)

            pipeline_token = pipeline_var.set(pipeline_name)

            started = perf_counter()

            try:
                log_event(
                    logger,
                    "pipeline_started",
                )

                result = function(
                    *args,
                    **kwargs,
                )

                error_code = getattr(
                    result,
                    "error_code",
                    None,
                )

                log_event(
                    logger,
                    "pipeline_finished",
                    level=(logging.WARNING if error_code else logging.INFO),
                    outcome=("failed" if error_code else "success"),
                    error_code=error_code,
                    document_id=getattr(
                        result,
                        "document_id",
                        None,
                    ),
                    duration_ms=round(
                        (perf_counter() - started) * 1000,
                        2,
                    ),
                )

                return result

            except Exception:
                log_event(
                    logger,
                    "pipeline_exception",
                    level=logging.ERROR,
                    exc_info=True,
                    outcome="failed",
                    duration_ms=round(
                        (perf_counter() - started) * 1000,
                        2,
                    ),
                )

                raise

            finally:
                request_id_var.reset(request_token)
                pipeline_var.reset(pipeline_token)

        return wrapper

    return decorator
