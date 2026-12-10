# Second judge: GPT-4.1 with the final (v2) judge prompt on every answer set, judge label only (no faithfulness).
# Stops before a job if the OpenAI judge cost passes $30. Log: results/rq2/logs/gpt41_judge.txt
$env:OPENAI_API_KEY = [Environment]::GetEnvironmentVariable('OPENAI_API_KEY', 'User')
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $PSScriptRoot
$py = 'python'  # or the full path of your virtual environment's python.exe
$log = (Join-Path $PSScriptRoot 'results') + '\rq2\logs\gpt41_judge.txt'
$judge = 'gpt-4.1-2025-04-14'
$Q = 'Qwen/Qwen2.5-3B-Instruct'; $G = 'gpt-4.1-mini-2025-04-14'
$jobs = @()
foreach ($set in @('test', 'pool')) {
  foreach ($pr in @('', 'template')) {
    foreach ($s in @('base', 'rag', 'ft', 'ftrag')) { $jobs += "$s|$Q|$set||$pr" }
    foreach ($s in @('base', 'rag')) { $jobs += "$s|$G|$set||$pr" }
  }
  foreach ($m in @($Q, $G)) { foreach ($c in @('adaptive/hybrid-e5/bge', 'fixed/hybrid-bgem3/bge')) { $jobs += "rag|$m|$set|$c|" } }
}
"start $(Get-Date)" | Out-File $log -Append
foreach ($j in $jobs) {
  $p = $j -split '\|'
  $cost = (& $py 17_openai_cost.py) -replace '.*cost \$', ''
  if ([double]$cost -gt 30) { "STOPPED at cost limit: $cost" | Out-File $log -Append; break }
  $a = @('08_rq2.py', 'evaluate', '--system', $p[0], '--model', $p[1], '--set', $p[2], '--judge-model', $judge, '--no-faith', '--workers', '8')
  if ($p[3]) { $a += @('--config', $p[3]) }
  if ($p[4]) { $a += @('--prompt', $p[4]) }
  "JOB $j" | Out-File $log -Append
  & $py @a *>> $log
  if ($LASTEXITCODE -ne 0) { "FAILED $j" | Out-File $log -Append }
}
"COST $(& $py 17_openai_cost.py)" | Out-File $log -Append
"ALL JOBS FINISHED $(Get-Date)" | Out-File $log -Append
