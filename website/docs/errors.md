---
sidebar_label: 오류 확인
description: API 요청에서 401, 403, 429 오류가 발생했을 때 확인할 사항입니다.
---

# 오류 확인

## 401 인증 오류 {#unauthorized}

호출한 경로와 키의 용도가 일치하는지 확인하세요.

| 요청 | 환경변수 |
| --- | --- |
| [임베딩](./embeddings.mdx) | `PYDEMIA_EMBEDDINGS_API_KEY` |
| [Codex 응답 생성](./responses.mdx) | `PYDEMIA_RESPONSES_API_KEY` |

새 터미널을 열었다면 [키를 다시 설정](./intro.md#setup)하세요. 같은 키로 `GET /v1/models`를 호출해 모델 ID를 확인할 수 있습니다.

## 403 접근 거부 {#forbidden}

예제는 로컬 터미널이나 서버에서 실행하세요. 게이트웨이는 브라우저에서 직접 보낸 요청을 거절합니다. 프런트엔드 코드에 API 키를 넣지 마세요.

## 429 요청 한도 {#rate-limit}

잠시 뒤 다시 시도하세요. 일괄 임베딩은 문자열을 한 요청에 묶어 보낼 수 있습니다. 요청당 최대 32개까지 묶으세요.
