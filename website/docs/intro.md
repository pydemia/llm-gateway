---
slug: /
sidebar_label: 시작하기
description: API 키 하나로 임베딩과 Codex Responses를 호출하고 로컬 터미널에서 예제를 실행하는 방법입니다.
---

# API 사용법

OpenAI SDK로 텍스트를 임베딩하거나 Codex에 질문할 수 있습니다. 기존 채용 공고 인덱스의 전처리와 공고 요약은 별도 워크플로를 사용하세요. 등록된 공고를 검색하려면 [채용 공고 LightRAG](https://lightrag.jobs.pydemia.ai/webui/)를 여세요.

| 작업 | 요청 경로 |
| --- | --- |
| [텍스트 또는 E5 토큰 ID 임베딩](./embeddings.mdx) | `POST /v1/embeddings` |
| [직접 지정한 지침으로 답변 생성](./responses.mdx) | `POST /v1/responses` |
| [기존 채용 공고 벡터 재현](./jobs.mdx#embeddings) | `POST /workflows/jobs/embeddings` |
| [공고 본문 요약](./jobs.mdx#summarize) | `POST /workflows/jobs/summarize` |

[게이트웨이 OpenAPI 명세(JSON)](https://llm-gateway.pydemia.ai/openapi.json)에서 실제로 지원하는 경로와 요청·응답 형식을 확인할 수 있습니다.

## API 키 준비 {#keys}

아카이브 운영자에게 API 키를 요청하세요. 키 하나로 게이트웨이의 모든 모델을 사용할 수 있습니다. 아카이브에 로그인한 뒤에도 API 호출에는 키가 필요합니다.

기존 임베딩 키와 Responses 키 중 어느 하나로 일반 API와 채용 공고 워크플로를 모두 호출할 수 있습니다. 두 키 모두 한국 시간 2027년 1월 1일 00:00에 만료됩니다. 새 키를 받으면 `PYDEMIA_LLM_GATEWAY_API_KEY` 값을 바꾸세요. 키를 발급하거나 사용 기한을 지정하는 절차는 [API 키 관리](./keys.md)에 있습니다.

SDK 기본 URL은 `https://llm-gateway.pydemia.ai/v1`입니다. HTTP로 직접 호출할 때는 `Authorization: Bearer <API 키>` 헤더를 보냅니다. 같은 키로 `GET /v1/models`를 호출하면 `multilingual-e5-small`과 `gpt-6.1-terra`가 모두 반환됩니다.

## 실행 준비 {#setup}

- **Python**은 `python -m pip install openai httpx`로 SDK와 워크플로 예제에 필요한 HTTP 클라이언트를 설치하세요. 환경변수를 설정하지 않았다면 실행할 때 키를 입력하세요.
- **cURL** 예제는 Bash에서 실행하세요. Windows에서는 WSL이나 Git Bash를 사용할 수 있습니다.
- **JavaScript와 TypeScript**는 Node.js 24 이상에서 `npm install openai`로 SDK를 설치하세요. 같은 예제를 JavaScript는 `example.mjs`, TypeScript는 `example.mts`로 저장하고 각각 `node example.mjs` 또는 `node example.mts`로 실행합니다. [공식 Node SDK](https://github.com/openai/openai-node)

Bash에서 아래 명령을 한 번 실행하고 받은 키를 입력하세요. 같은 터미널에서 Python, cURL, Node.js 예제가 모두 `PYDEMIA_LLM_GATEWAY_API_KEY`를 읽습니다.

```bash
read -rsp 'API 키: ' PYDEMIA_LLM_GATEWAY_API_KEY && export PYDEMIA_LLM_GATEWAY_API_KEY; echo
```

같은 터미널에서 [Embeddings](./embeddings.mdx), [Responses](./responses.mdx), [채용 공고 워크플로](./jobs.mdx) 예제를 실행하세요. 요청이 실패하면 [오류 확인](./errors.md)에서 상태 코드를 찾으세요.
