import logging
import time
import uuid
from typing import Callable
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("agent_platform")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = str(uuid.uuid4())[:8]
        request.state.request_id = request_id
        t0 = time.monotonic()
        logger.info("→ %s %s | id=%s", request.method, request.url.path, request_id)
        response = await call_next(request)
        elapsed = round((time.monotonic() - t0) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Processing-Time-Ms"] = str(elapsed)
        logger.info("← %s %s | id=%s | %d | %sms", request.method, request.url.path, request_id, response.status_code, elapsed)
        return response
