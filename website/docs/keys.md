---
sidebar_label: API 키 관리
description: 여러 키를 동시에 사용하고 만료 기한을 지정하거나 특정 키를 회수하는 방법입니다.
---

# API 키 관리

하나의 키 데이터베이스에서 여러 API 키를 관리합니다. 각 키로 게이트웨이의 모든 모델을 사용할 수 있고, 키마다 만료 시각을 다르게 지정하거나 기한 없이 발급할 수 있습니다.

## 사용자

운영자에게 사용할 기간을 알려 주세요. 발급받은 키를 [`PYDEMIA_LLM_GATEWAY_API_KEY`에 설정](./intro.md#setup)하고 `GET /v1/models`를 호출하면 `multilingual-e5-small`과 `gpt-6.1-terra`가 모두 반환됩니다.

기존 임베딩 키와 Responses 키 중 어느 하나로 일반 API와 채용 공고 워크플로를 모두 호출할 수 있습니다. 두 키 모두 한국 시간 2027년 1월 1일 00:00에 만료됩니다.

만료 시각부터 새 요청에 `401`이 반환됩니다. 만료 전에 후속 키를 발급받으면 두 키가 모두 유효한 동안 전환할 수 있습니다.

## 운영자

관리 명령은 게이트웨이가 사용하는 키 데이터베이스에 쓰기 권한이 있는 호스트에서 실행합니다. 아래 Bash 예제에서 `LLM_GATEWAY_KEY_DB`에는 공용 키 데이터베이스 경로를, `KEY_OUT`에는 소유자 전용 디렉터리 안에 새로 만들 키 파일의 경로를 설정하세요.

```bash
python -m llm_gateway.keys --db "${LLM_GATEWAY_KEY_DB:?}" issue \
  --name project-january \
  --expires-at '2027-02-01T00:00:00+09:00' \
  --out "${KEY_OUT:?}"
```

이 예제의 키는 한국 시간 1월 31일 끝까지 유효합니다. 만료 기한이 필요 없으면 `--expires-at`과 그 값 대신 `--no-expiry`를 사용하세요. 새 키 값은 출력 파일에서 한 번 확보해 수신자를 지정할 수 있는 비밀번호 관리자로 전달하세요. 데이터베이스에는 검증용 해시가 저장됩니다.

```bash
python -m llm_gateway.keys --db "${LLM_GATEWAY_KEY_DB:?}" list
python -m llm_gateway.keys --db "${LLM_GATEWAY_KEY_DB:?}" revoke --name project-january
```

`list`로 키 이름과 만료 시각, 상태를 확인할 수 있습니다. `revoke`는 지정한 키의 접근을 즉시 회수합니다. 키 발급·회수는 다음 요청부터 적용되며 서비스 재시작은 필요하지 않습니다.
