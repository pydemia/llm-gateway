# llm-gateway

OpenAI 호환 API를 제공하는 Python 패키지입니다. 기본 모드에서는 로그인된 Codex CLI로 Responses와 Chat Completions를 처리합니다. `--embeddings-only` 모드에서는 다국어 E5 모델을 실행합니다.

Python, cURL, JavaScript와 TypeScript 호출 예제는 [LLM Gateway 사용 문서](https://llm-gateway.pydemia.ai/docs/)에서 볼 수 있습니다. 문서 소스는 `website/`에 있으며, 이 디렉터리에서 `npm ci`와 `npm run build`를 실행하면 정적 사이트가 생성됩니다.

게이트웨이에서 발급한 API 키 하나로 모든 모델을 사용할 수 있습니다. 다음 명령으로 Bash에서 키를 한 번 설정하세요. `GET /v1/models`를 호출하면 `multilingual-e5-small`과 `gpt-6.1-terra`가 모두 반환됩니다.

```bash
read -rsp 'API 키: ' PYDEMIA_LLM_GATEWAY_API_KEY && export PYDEMIA_LLM_GATEWAY_API_KEY; echo
```

## Codex Responses API

`POST https://llm-gateway.pydemia.ai/v1/responses`에 모델 ID `gpt-6.1-terra`를 지정합니다.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://llm-gateway.pydemia.ai/v1",
    api_key=os.environ["PYDEMIA_LLM_GATEWAY_API_KEY"],
)
response = client.responses.create(
    model="gpt-6.1-terra",
    input="임베딩 검색의 원리를 한 문장으로 설명해 줘.",
    store=False,
)
print(response.output_text)
```

문자열·메시지 배열 입력, `instructions`, JSON Schema 구조화 출력, function 호출과 도구 결과 입력을 지원합니다. 대화를 이어가려면 이전 입력과 `response.output`을 다음 요청의 `input`에 포함합니다. 응답은 저장하지 않으며 `previous_response_id`는 사용할 수 없습니다. `stream=True`는 Codex가 생성을 마친 뒤 SSE 이벤트를 전달합니다. 이미지·오디오 입력, 내장 웹 검색, `max_output_tokens`는 지원 범위 밖입니다.

## 팀 임베딩 API

같은 키로 `POST /v1/embeddings`에 모델 ID `multilingual-e5-small`을 지정합니다.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://llm-gateway.pydemia.ai/v1",
    api_key=os.environ["PYDEMIA_LLM_GATEWAY_API_KEY"],
)
result = client.embeddings.create(
    model="multilingual-e5-small",
    input=["query: 한국어 검색", "passage: 한국어 문서를 임베딩해 검색합니다."],
)
print(len(result.data[0].embedding))  # 384
```

질문에는 `query: `, 문서에는 `passage: `를 붙입니다. 접두어를 생략하면 기본값은 문서입니다. 배치 전체를 질문으로 처리하려면 접두어 없이 `extra_body={"input_type": "query"}`를 전달할 수 있습니다. 명시적인 접두어가 우선합니다. 문자열 한 개 또는 최대 32개의 문자열을 입력할 수 있고, 각 입력은 최대 512토큰으로 자릅니다. 응답은 입력 순서대로 L2 정규화된 384차원 벡터를 반환합니다.

### 임베딩 모드 배포

Python 3.11~3.13 환경에 `uv sync --locked --extra embeddings`로 설치합니다. 최초 기동 시 고정된 ONNX FP16 가중치와 토크나이저를 내려받습니다. [모델 리비전](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78)

공개 배포는 `GATEWAY_MODEL_DIR`에 모델, `GATEWAY_KEYRING_DIR`에 모든 클라이언트 키를 검증할 `keys.sqlite3`를 둡니다. 두 디렉터리와 `GATEWAY_ORIGIN_KEY_FILE`은 절대경로로 설정하세요. 후자는 프록시와 추론 서버 사이에서만 쓰는 내부 자격증명 파일입니다. 소유자 전용 디렉터리에 `secrets.token_urlsafe(48)`로 생성한 값을 저장하고, Codex 호스트의 Windows 실행 스크립트에도 같은 값을 담은 파일을 `-KeyFile`로 지정합니다.

```bash
install -d -m 700 "${GATEWAY_KEYRING_DIR:?}"
python3 src/llm_gateway/keys.py --db "$GATEWAY_KEYRING_DIR/keys.sqlite3" import-key \
  --name team-project --from-file "${EXISTING_CLIENT_KEY_FILE:?}" \
  --expires-at '2027-01-01T00:00:00+09:00'
```

기존 키가 여러 개면 같은 데이터베이스에 서로 다른 이름으로 등록합니다. 새 키 발급, 상태 조회, 개별 회수에는 같은 CLI의 `issue`, `list`, `revoke` 명령을 사용합니다. [API 키 관리](https://llm-gateway.pydemia.ai/docs/keys/)

`docker compose -f deploy/embeddings/compose.yaml --profile public up -d --build`로 시작하고 HTTPS 터널을 `127.0.0.1:14379`에 연결합니다. 프록시는 14380번의 키 검증 서비스를 통해 각 요청을 인증한 뒤, 임베딩 요청은 14377번, Responses 요청은 14378번으로 전달합니다. Codex가 다른 컴퓨터에서 실행된다면 SSH 원격 포워딩으로 서버의 14378번 루프백 포트와 Codex Gateway를 연결합니다. Codex 컴퓨터의 로그인 세션과 터널은 Responses 호출에 필요합니다.

## Codex 모드 설치와 실행

Python 3.11~3.13과 Codex CLI가 필요합니다. Gateway 전용 가상환경을
만든 뒤 설치합니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
cp .env.example .env.local
chmod 600 .env.local
```

`.env.local`의 `LOCAL_CODEX_GATEWAY_API_KEY`를 무작위로 생성한 24자 이상
ASCII 키로 바꾸고, 사용할 모델·effort·Codex CLI 경로를 설정합니다.
Codex CLI 로그인은 해당 CLI에서 미리 완료해야 합니다. 환경파일은 Git에
포함하지 않습니다. `uv`가 있다면 아래처럼 실행할 수 있습니다.

```bash
uv run --no-sync --env-file .env.local llm-gateway --port 18080
```

일반 가상환경에서는 환경변수를 설정한 뒤 실행합니다.

```bash
set -a
. ./.env.local
set +a
.venv/bin/llm-gateway --port 18080
```

`python -m llm_gateway --port 18080`도 같습니다. 기본 포트는 18080이며,
서버는 항상 `127.0.0.1`에 bind합니다. 다른 프로세스가 접근할 때는 같은
호스트의 loopback 주소와 Gateway Bearer 키를 사용합니다.

단독 실행에서도 `LLM_GATEWAY_KEY_DB`를 지정하면 그 데이터베이스의 키로 인증합니다. 위 공개 배포에서는 프록시 앞단에서 통합 키를 검증하고 추론 서버에는 내부 자격증명을 전달합니다.

| 환경변수 | 의미 |
|---|---|
| `LOCAL_CODEX_GATEWAY_MODEL` | 요청에 노출할 우선 모델 ID |
| `LOCAL_CODEX_GATEWAY_FALLBACK_MODELS` | 후속 모델의 JSON 문자열 배열, 기본 `[]` |
| `LOCAL_CODEX_GATEWAY_EFFORT` | CLI 실행에 고정할 effort |
| `LOCAL_CODEX_GATEWAY_AZURE_DEPLOYMENT` | Azure OpenAI 호환 경로에서 사용할 배포 이름. 설정하지 않으면 해당 경로를 사용할 수 없음 |
| `LOCAL_CODEX_GATEWAY_API_KEY` | HTTP Bearer 또는 Azure `api-key` 인증에 쓰는 Gateway 전용 키 |
| `LOCAL_CODEX_GATEWAY_BINARY` | Codex CLI 실행 파일, 기본 `codex` |
| `LOCAL_CODEX_GATEWAY_TIMEOUT` | 요청 제한 시간(초), 기본 120, 최대 900 |

예시 환경파일은 Terra medium → Sol medium → Luna medium 순서입니다.
모델 사용 불가나 사용량 제한이 명시된 경우에만 다음 모델을 시도합니다.
응답의 `model`에는 실제 사용 모델을 기록합니다. 서로 다른 모델·effort를
고정해서 비교하려면 포트별로 Gateway를 실행하고 fallback을 비웁니다.

설정 확인은 인증된 `GET /health/ready` 또는 `GET /v1/models`를 사용합니다.
모델 호출은 아래 요청 형식입니다.

```http
POST /v1/chat/completions
Authorization: Bearer <Gateway 전용 키>
Content-Type: application/json

{"model":"gpt-5.6-terra","messages":[{"role":"user","content":"안녕하세요"}]}
```

OpenAI SDK의 `base_url`은 `http://127.0.0.1:18080/v1`입니다. 이 경로는
Bearer 키를 사용하며 요청의 `model`은 `LOCAL_CODEX_GATEWAY_MODEL`과
일치해야 합니다.

Azure OpenAI SDK는 `azure_endpoint=http://127.0.0.1:18080`과
`azure_deployment=LOCAL_CODEX_GATEWAY_AZURE_DEPLOYMENT`로 연결합니다.
이 경로는 SDK의 `api-key` 헤더 또는 Bearer 키를 받습니다. 요청의 `model`은
배포 이름과 일치해야 하며 Gateway는 이를 설정된 Codex 모델로 매핑합니다.
`api-version` 쿼리는 SDK 연결을 위해 받지만 버전별 Azure 동작은 구현하지
않습니다. 두 경로 모두 응답의 `model`에 실제 호출한 Codex 모델을 기록합니다.

```python
import os
from openai import AzureOpenAI, OpenAI

gateway_key = os.environ["LOCAL_CODEX_GATEWAY_API_KEY"]
openai_client = OpenAI(api_key=gateway_key, base_url="http://127.0.0.1:18080/v1")
azure_client = AzureOpenAI(
    api_key=gateway_key,
    azure_endpoint="http://127.0.0.1:18080",
    azure_deployment=os.environ["LOCAL_CODEX_GATEWAY_AZURE_DEPLOYMENT"],
    api_version="2024-10-21",
)

openai_client.chat.completions.create(
    model=os.environ["LOCAL_CODEX_GATEWAY_MODEL"],
    messages=[{"role": "user", "content": "안녕하세요"}],
)
azure_client.chat.completions.create(
    model=os.environ["LOCAL_CODEX_GATEWAY_AZURE_DEPLOYMENT"],
    messages=[{"role": "user", "content": "안녕하세요"}],
)
```

`reasoning_effort`를 요청에 넣는 경우에도 Gateway 설정과 일치해야 합니다.

## Codex 모드 제공 범위

- 비스트리밍 Chat Completions의 텍스트·JSON·function tool calls를
  처리합니다. 실제 도구 실행은 호출 애플리케이션이 담당합니다.
- `response_format.type=json_schema`의 strict JSON Schema를 Codex CLI의
  `--output-schema`로 전달합니다. 선택 후보의 `enum`도 전달합니다.
- function parameters는 검증된 JSON object로 생성하고 HTTP 응답의
  `function.arguments`에서 JSON 문자열로 직렬화합니다.
- 외부 JSON Schema 참조와 strict function의 `$id`·anchor·dynamic 참조는
  지원하지 않습니다. strict JSON 응답과 도구 호출의 동시 사용도 거절합니다.
- Chat Completions는 비스트리밍으로 제공하며, Responses는 SSE로도 받을 수 있습니다.

요청마다 임시 작업 디렉터리에서 `codex exec --ephemeral`을 실행합니다.
사용자 Codex 설정과 프로젝트 문서를 로드하지 않고 shell·웹·앱·하위
agent 등의 도구를 비활성화합니다. CLI에는 `read-only` sandbox를
지정합니다. Gateway 키와 DB 관련 환경변수는 자식 프로세스에 전달하지
않으며, 요청 본문과 모델 응답을 별도 로그에 남기지 않습니다. 요청 취소와
timeout 시 POSIX에서는 CLI process group을, Windows에서는 Job Object에 속한 프로세스를 종료합니다. Windows는 `LOCAL_CODEX_GATEWAY_BINARY`에 설치된 네이티브 `codex.exe` 경로를 지정합니다. [Windows 실행 스크립트](deploy/windows/start-responses.ps1)

브라우저의 직접 호출은 거절합니다. 로컬 호스트가 아닌 연결도 거절하며
모든 endpoint에 인증을 요구합니다. 외부 클라이언트는 HTTPS 프록시를 통해 접속합니다.

## 개발과 검증

```bash
.venv/bin/python -m pip install -e '.[dev,embeddings]'
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests
.venv/bin/python -m mypy src/llm_gateway
.venv/bin/python -m build
```

테스트는 실제 모델 없이 OpenAI/Azure OpenAI SDK 요청, HTTP 인증,
Chat Completions 변환, LangChain 호환, CLI subprocess 종료를 확인합니다.
실제 Codex 모델 호출은 별도로 수행해야 합니다.
