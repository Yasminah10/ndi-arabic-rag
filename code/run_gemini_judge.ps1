param([string]$Jobs)
# Each job: system|model|set|config|prompt  (config and prompt may be empty)
$env:GEMINI_API_KEY = [Environment]::GetEnvironmentVariable('GEMINI_API_KEY', 'User')
$env:GEMINI_THINKING = 'low'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $PSScriptRoot
$py = 'python'  # or the full path of your virtual environment's python.exe
$log = (Join-Path $PSScriptRoot 'results') + '\rq2\logs\gemini_judge.txt'
$judge = 'gemini-3.8-flash'
"start $(Get-Date)" | Out-File $log -Append
foreach ($j in ($Jobs -split ';')) {
  $p = $j -split '\|'
  $cost = (& $py 14_gemini_cost.py) -replace '.*cost \$', ''
  if ([double]$cost -gt 30) { "STOPPED at cost limit: $cost" | Out-File $log -Append; break }
  $a = @('08_rq2.py', 'evaluate', '--system', $p[0], '--model', $p[1], '--set', $p[2], '--judge-model', $judge, '--workers', $(if ($env:JUDGE_WORKERS) { $env:JUDGE_WORKERS } else { '10' }))
  if ($p[3]) { $a += @('--config', $p[3]) }
  if ($p[4]) { $a += @('--prompt', $p[4]) }
  "JOB $j" | Out-File $log -Append
  & $py @a *>> $log
  if ($LASTEXITCODE -ne 0) {
    if ((((Get-Content $log -Tail 8) -join ' ') -replace "`0", '') -match 'DAILY_QUOTA') { "STOPPED daily quota at $j" | Out-File $log -Append; break }
    "FAILED $j" | Out-File $log -Append
  }
}
"COST $(& $py 14_gemini_cost.py)" | Out-File $log -Append
"DONE $(Get-Date)" | Out-File $log -Append
