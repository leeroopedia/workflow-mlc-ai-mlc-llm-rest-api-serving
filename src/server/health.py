"""Health check utilities for the MLC-LLM REST server.

Provides functions to verify that the server is running and responsive
before sending inference requests.
"""

import logging
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)


def wait_for_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    timeout: float = 300.0,
    interval: float = 2.0,
) -> bool:
    """Wait for the server to become ready.

    Polls the /v1/models endpoint until the server responds with HTTP 200
    or the timeout is exceeded.

    Args:
        host: Server hostname.
        port: Server port.
        timeout: Maximum time to wait in seconds.
        interval: Polling interval in seconds.

    Returns:
        True if the server is ready, False if the timeout was exceeded.
    """
    url = f"http://{host}:{port}/v1/models"
    start_time = time.time()

    logger.info("Waiting for server at %s:%d to become ready...", host, port)

    while time.time() - start_time < timeout:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                elapsed = time.time() - start_time
                logger.info("Server is ready (took %.1f seconds)", elapsed)
                return True
        except requests.ConnectionError:
            pass
        except requests.Timeout:
            pass

        time.sleep(interval)

    logger.error("Server did not become ready within %.0f seconds", timeout)
    return False


def check_server_health(
    host: str = "127.0.0.1",
    port: int = 8000,
) -> Optional[dict]:
    """Check the current health of a running server.

    Queries the /v1/models endpoint to verify the server is responsive
    and returns information about served models.

    Args:
        host: Server hostname.
        port: Server port.

    Returns:
        Dict with server status and model list, or None if unreachable.
    """
    url = f"http://{host}:{port}/v1/models"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            models = [m["id"] for m in data.get("data", [])]
            return {
                "status": "healthy",
                "models": models,
                "endpoint": f"http://{host}:{port}",
            }
        return {
            "status": "unhealthy",
            "http_status": response.status_code,
            "endpoint": f"http://{host}:{port}",
        }
    except requests.ConnectionError:
        return None
    except requests.Timeout:
        return {"status": "timeout", "endpoint": f"http://{host}:{port}"}
