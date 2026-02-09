#!/usr/bin/env python3
"""Check the health of a running MLC-LLM REST API server.

Usage:
    python scripts/health_check.py
    python scripts/health_check.py --host 0.0.0.0 --port 8080
    python scripts/health_check.py --wait --timeout 120
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.server.health import check_server_health, wait_for_server

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Check MLC-LLM REST API server health.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="Server host"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Server port"
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for the server to become ready instead of single check",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Timeout in seconds when using --wait (default: 300)",
    )
    args = parser.parse_args()

    if args.wait:
        ready = wait_for_server(
            host=args.host, port=args.port, timeout=args.timeout
        )
        sys.exit(0 if ready else 1)

    result = check_server_health(host=args.host, port=args.port)

    if result is None:
        logger.error(
            "Cannot connect to server at %s:%d", args.host, args.port
        )
        sys.exit(1)

    print(json.dumps(result, indent=2))
    sys.exit(0 if result.get("status") == "healthy" else 1)


if __name__ == "__main__":
    main()
