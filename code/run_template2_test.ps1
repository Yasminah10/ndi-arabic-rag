# Template v2 with the adaptive (structure-aware) chunks: pool only, GPT-4.1-mini, both judges.
$env:OPENAI_API_KEY = [Environment]::GetEnvironmentVariable('OPENAI_API_KEY', 'User')
$env:GEMINI_API_KEY = [Environment]::GetEnvironmentVariable('GEMINI_API_KEY', 'User')
$env:GEMINI_THINKING = 'low'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $PSScriptRoot
$py = 'python'  # or the full path of your virtual environment's python.exe
$log = Join-Path $PSScriptRoot 'results\rq2\logs\template2_test.txt'
$G = 'gpt-4.1-mini-2025-04-14'; $C = 'fixed/hybrid-e5/bge'
"start tpl2 test $(Get-Date)" | Out-File $log -Append
foreach ($pr in @('template2')) {
  "GEN rag|$G|test|$C|$pr" | Out-File $log -Append
  & $py 22_parallel_generate.py --system rag --model $G --set test --prompt $pr --workers 8 *>> $log
  foreach ($judge in @('gemini-3.8-flash', 'gpt-4.1-2025-04-14')) {
    "JUDGE $judge rag|$G|test|$C|$pr" | Out-File $log -Append
    & $py 08_rq2.py evaluate --system rag --model $G --set test --prompt $pr --judge-model $judge --no-faith --workers 8 *>> $log
  }
}
"TEST DONE $(Get-Date)" | Out-File $log -Append
