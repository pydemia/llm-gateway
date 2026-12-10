"""로컬 인터페이스에만 Gateway를 기동한다."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="pydemia LLM Gateway")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--embeddings-only", action="store_true", help="Serve the E5 model API")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port는 1~65535 범위여야 합니다.")
    uvicorn.run(
        "llm_gateway.app:create_embeddings_app"
        if args.embeddings_only else "llm_gateway.app:create_app",
        factory=True,
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        # The embedding origin authenticates the local TLS proxy's socket peer.
        proxy_headers=not args.embeddings_only,
    )


if __name__ == "__main__":
    main()
