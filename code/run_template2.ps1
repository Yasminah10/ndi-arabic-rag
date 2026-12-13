# Output template (template2 in 08_rq2.py), GPT-4.1-mini RAG, selected configuration: pool run used to select the template.
# Generates the answers, then judges them with Gemini (main) and GPT-4.1 (check), judge label only.
# Log: results/rq2/logs/template2.txt
$env:OPENAI_API_KEY = [Environment]::GetEnvironmentVariable('OPENAI_API_KEY', 'User')
$env:GEMINI_API_KEY = [Environment]::GetEnvironmentVariable('GEMINI_API_KEY', 'User')
$env:GEMINI_THINKING = 'low'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $PSScriptRoot
$py = 'python'  # or the full path of your virtual environment's python.exe
$log = Join-Path $PSScriptRoot 'results\rq2\logs\template2.txt'
$G = 'gpt-4.1-mini-2025-04-14'
"start $(Get-Date)" | Out-File $log -Append
foreach ($pr in @('template2')) {
  foreach ($set in @('pool')) {
    "GEN rag|$G|$set|$pr" | Out-File $log -Append
    & $py 22_parallel_generate.py --system rag --model $G --set $set --prompt $pr --workers 8 *>> $log
    if ($LASTEXITCODE -ne 0) { "FAILED GEN $pr $set" | Out-File $log -Append; continue }
    foreach ($judge in @('gemini-3.8-flash', 'gpt-4.1-2025-04-14')) {
      "JUDGE $judge rag|$G|$set|$pr" | Out-File $log -Append
      & $py 08_rq2.py evaluate --system rag --model $G --set $set --prompt $pr --judge-model $judge --no-faith --workers 8 *>> $log
      if ($LASTEXITCODE -ne 0) { "FAILED JUDGE $judge $pr $set" | Out-File $log -Append }
    }
  }
}
"COST OpenAI: $(& $py 17_openai_cost.py)" | Out-File $log -Append
"COST Gemini: $(& $py 14_gemini_cost.py)" | Out-File $log -Append
"ALL DONE $(Get-Date)" | Out-File $log -Append
