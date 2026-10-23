"""로컬 인터페이스에만 Gateway를 기동한다."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="로컬 테스트 전용 Codex Gateway")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port는 1~65535 범위여야 합니다.")
    uvicorn.run(
        "llm_gateway.app:create_app",
        factory=True,
        host="127.0.0.1",
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
