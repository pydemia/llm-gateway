---
slug: /
sidebar_label: 시작하기
description: 임베딩과 Codex Responses API 키를 준비하고 로컬 터미널에서 예제를 실행하는 방법입니다.
---

# API 사용법

공고와 검색어를 벡터로 바꾸거나, 공고 본문을 Codex에 보내 요약할 수 있습니다. 등록된 공고를 검색하려면 [채용 공고 LightRAG](https://lightrag.jobs.pydemia.ai/webui/)를 여세요.

| 작업 | 요청 경로 |
| --- | --- |
| [검색어와 공고의 유사도 계산](./embeddings.mdx) | `POST /v1/embeddings` |
| [Codex로 공고 요약하기](./responses.mdx) | `POST /v1/responses` |

## API 키 준비 {#keys}

아카이브 운영자에게 사용할 API의 키를 요청하세요. 외부 팀원용 임베딩 키와 Codex Responses 키는 권한이 다릅니다. 아카이브에 로그인한 뒤에도 API 호출에는 해당 키가 필요합니다.

SDK 기본 URL은 `https://llm-gateway.pydemia.ai/v1`입니다. HTTP로 직접 호출할 때는 `Authorization: Bearer <API 키>` 헤더를 보냅니다. 같은 키로 `GET /v1/models`를 호출하면 사용 가능한 모델 ID를 확인할 수 있습니다.

## 실행 준비 {#setup}

- **Python**은 `python -m pip install openai`로 SDK를 설치하세요. 예제를 실행하면 키를 입력할 수 있습니다.
- **cURL** 예제는 Bash에서 실행하세요. Windows에서는 WSL이나 Git Bash를 사용할 수 있습니다.
- **JavaScript와 TypeScript**는 Node.js 24 이상에서 `npm install openai`로 SDK를 설치하세요. 같은 예제를 JavaScript는 `example.mjs`, TypeScript는 `example.mts`로 저장하고 각각 `node example.mjs` 또는 `node example.mts`로 실행합니다. [공식 Node SDK](https://github.com/openai/openai-node)

cURL과 Node.js는 환경변수에서 키를 읽습니다. Bash에서 사용할 API에 맞는 줄만 실행하고, 프롬프트가 뜨면 받은 키를 붙여 넣으세요.

### 임베딩 키

```bash
read -rsp '임베딩 키: ' PYDEMIA_EMBEDDINGS_API_KEY && export PYDEMIA_EMBEDDINGS_API_KEY; echo
```

### Responses 키

```bash
read -rsp 'Responses 키: ' PYDEMIA_RESPONSES_API_KEY && export PYDEMIA_RESPONSES_API_KEY; echo
```

같은 터미널에서 [임베딩](./embeddings.mdx) 또는 [Responses](./responses.mdx) 예제를 실행하세요. 요청이 실패하면 [오류 확인](./errors.md)에서 상태 코드를 찾으세요.
