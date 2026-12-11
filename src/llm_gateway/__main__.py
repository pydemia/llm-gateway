"""로컬 인터페이스에만 Gateway를 기동한다."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="pydemia LLM Gateway")
    parser.add_argument("--port", type=int, default=18080)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--embeddings-only", action="store_const", dest="factory",
        const="create_embeddings_app", help="Serve the E5 model API",
    )
    mode.add_argument(
        "--key-authority", action="store_const", dest="factory",
        const="create_key_authority_app", help="Authenticate public API keys and list models",
    )
    parser.set_defaults(factory="create_app")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port는 1~65535 범위여야 합니다.")
    uvicorn.run(
        f"llm_gateway.app:{args.factory}",
        factory=True,
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        # The reverse proxy's local socket peer is the trusted caller.
        proxy_headers=args.factory == "create_app",
    )


if __name__ == "__main__":
    main()
