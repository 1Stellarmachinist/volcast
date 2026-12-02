$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'C:\Users\Daniel\volcast'
# Key location, in priority order:
#   1. $env:VOLCAST_KALSHI_PRIVATE_KEY_PATH (set once, e.g. as a User env var)
#   2. ~\.secrets\kalshi.pem                (current default; outside Documents so
#                                            OneDrive does not sync it)
#   3. the original Documents path          (legacy fallback, may not exist)
$source = $env:VOLCAST_KALSHI_PRIVATE_KEY_PATH
if (-not $source) { $source = Join-Path $env:USERPROFILE '.secrets\kalshi.pem' }
if (-not (Test-Path -LiteralPath $source)) {
  $legacy = 'C:\Users\Daniel\Documents\Cpathtokalshi-private-key.pem.txt'
  if (Test-Path -LiteralPath $legacy) { $source = $legacy }
}
if (-not (Test-Path -LiteralPath $source)) {
  Write-Host "Kalshi key not found. Looked for:"
  Write-Host "  `$env:VOLCAST_KALSHI_PRIVATE_KEY_PATH"
  Write-Host "  $(Join-Path $env:USERPROFILE '.secrets\kalshi.pem')"
  Write-Host '  C:\Users\Daniel\Documents\Cpathtokalshi-private-key.pem.txt'
  Read-Host 'Press Enter to close'
  exit 3
}
Write-Host "Using key file: $source"
$text = Get-Content -LiteralPath $source -Raw
$pemMatch = [regex]::Match($text, '(?s)-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----.*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')
# The saved file is not strictly "key=value": the ID line reads like
#   api key <uuid>   (no colon or equals). So accept the ID in three shapes:
#   api key: <id> | api_key=<id> | "api key" followed by whitespace and the id.
$idCandidates = @(
  [regex]::Match($text, '(?im)(?:api[_ -]?key(?:[_ -]?id)?|key[_ -]?id)\s*[:=]\s*(?<id>[A-Za-z0-9_-]{8,})'),
  [regex]::Match($text, '(?im)^\s*api\s+key\s+(?<id>[A-Za-z0-9_-]{8,})\s*$'),
  [regex]::Match($text, '(?im)\b(?<id>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b'),
  [regex]::Match($text, '(?im)\b(?<id>[A-Za-z0-9_-]{20,})\b')
)
$idMatch = $idCandidates | Where-Object Success | Select-Object -First 1
Write-Host "Saved file found: $([bool](Test-Path $source))"
Write-Host "Private PEM found: $($pemMatch.Success)"
Write-Host "API key ID found: $([bool]$idMatch)"
if (!$pemMatch.Success -or !$idMatch) { Write-Host 'The saved file format needs manual review. No secret was printed.'; Read-Host 'Press Enter to close'; exit 2 }
$apiKey = $idMatch.Groups['id'].Value
$tempKey = Join-Path $env:TEMP ('volcast-kalshi-' + [guid]::NewGuid().ToString('N') + '.pem')
$pemMatch.Value | Set-Content -LiteralPath $tempKey -Encoding ascii -NoNewline
$env:VOLCAST_KALSHI_API_KEY = $apiKey
$env:VOLCAST_KALSHI_PRIVATE_KEY_PATH = $tempKey
Write-Host 'Both credentials loaded locally. Starting the read-only WebSocket markout study.'
try {
  & '.\.venv\Scripts\python.exe' -m volcast kalshi --db '.volcast\markout-ws.db' markout-ws --duration 900 --markets 50
  $node = Get-Command node.exe -ErrorAction SilentlyContinue
  if ($node) {
    & $node.Source 'C:\Users\Daniel\fasttrade\live\markout.mjs' --report --json-report 'C:\Users\Daniel\fasttrade\live\markout-report.json'
  } else {
    Write-Host 'Fasttrade JSON export was skipped because node.exe is not on PATH.'
  }
} finally {
  Remove-Item -LiteralPath $tempKey -Force -ErrorAction SilentlyContinue
  Remove-Item Env:VOLCAST_KALSHI_API_KEY -ErrorAction SilentlyContinue
  Remove-Item Env:VOLCAST_KALSHI_PRIVATE_KEY_PATH -ErrorAction SilentlyContinue
  Write-Host 'Temporary key file removed.'
}
