# Start the gateway under the Windows user who signed in to Codex.
param(
    [string]$Runtime = (Join-Path $env:LOCALAPPDATA 'Pydemia\llm-gateway'),
    [string]$Model = 'gpt-6.1-terra',
    [string]$Effort = 'low',
    [string]$KeyFile = (Join-Path $Runtime 'responses.key'),
    [switch]$TrustProxyOwner,
    [int]$Port = 14378
)
$ErrorActionPreference = 'Stop'
$env:LOCAL_CODEX_GATEWAY_API_KEY = [IO.File]::ReadAllText($KeyFile).Trim()
$env:LLM_GATEWAY_TRUST_PROXY_OWNER = [int]$TrustProxyOwner.IsPresent
$env:LLM_GATEWAY_RESPONSE_DB = Join-Path $Runtime 'responses.sqlite3'
if (-not $env:LOCAL_CODEX_GATEWAY_BINARY) {
    $codexPackage = Join-Path $env:APPDATA 'npm\node_modules\@openai\codex\node_modules\@openai'
    $env:LOCAL_CODEX_GATEWAY_BINARY = (Get-Item (Join-Path $codexPackage 'codex-win32-*\vendor\*\bin\codex.exe') |
        Select-Object -First 1).FullName
}
$env:LOCAL_CODEX_GATEWAY_MODEL = $Model
$env:LOCAL_CODEX_GATEWAY_EFFORT = $Effort
$env:LOCAL_CODEX_GATEWAY_FALLBACK_MODELS = '[]'
$env:LOCAL_CODEX_GATEWAY_TIMEOUT = '90'
& (Join-Path $Runtime 'venv\Scripts\python.exe') -m llm_gateway --port $Port
exit $LASTEXITCODE
