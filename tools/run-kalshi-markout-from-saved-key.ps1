$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'C:\Users\Daniel\volcast'
$source = 'C:\Users\Daniel\Documents\Cpathtokalshi-private-key.pem.txt'
$text = Get-Content -LiteralPath $source -Raw
$pemMatch = [regex]::Match($text, '(?s)-----BEGIN (?:RSA )?PRIVATE KEY-----.*?-----END (?:RSA )?PRIVATE KEY-----')
$idCandidates = @(
  [regex]::Match($text, '(?im)(?:api[_ -]?key(?:[_ -]?id)?|key[_ -]?id)\s*[:=]\s*(?<id>[A-Za-z0-9_-]{8,})'),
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
