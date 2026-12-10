# Runs the queued judging jobs; if Gemini's daily quota stops them, waits an hour and tries again (up to 48 times).
# Finished calls are cached, so every retry continues where the last one stopped.
param([string]$Jobs)
$code = $PSScriptRoot
$log = "$code\results\rq2\logs\gemini_judge.txt"
for ($i = 1; $i -le 48; $i++) {
  & powershell -NoProfile -ExecutionPolicy Bypass -File "$code\run_gemini_judge.ps1" -Jobs $Jobs
  $tail = ((Get-Content $log -Tail 4) -join ' ') -replace "`0", ''
  if ($tail -notmatch 'STOPPED daily quota') { "ALL JOBS FINISHED $(Get-Date)" | Out-File $log -Append; break }
  "waiting 1 h for the daily quota (try $i) $(Get-Date)" | Out-File $log -Append
  Start-Sleep -Seconds 3600
}
