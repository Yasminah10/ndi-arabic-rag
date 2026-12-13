# Judge the Qwen answers with template v2 (from Colab round 3). Usage: run_qwen_tpl2_judge.ps1 rag-tpl2|ftrag-tpl2
# COLAB_OUT: folder with the answers downloaded from colab/rq2_round3.ipynb
param([string]$Name = 'rag-tpl2')
$env:OPENAI_API_KEY = [Environment]::GetEnvironmentVariable('OPENAI_API_KEY', 'User')
$env:GEMINI_API_KEY = [Environment]::GetEnvironmentVariable('GEMINI_API_KEY', 'User')
$env:GEMINI_THINKING = 'low'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $PSScriptRoot
$py = 'python'  # or the full path of your virtual environment's python.exe
$log = Join-Path $PSScriptRoot "results\rq2\logs\qwen_$Name.txt"
$f = "gen_$($Name)_Qwen_Qwen2.5-3B-Instruct.json"
Copy-Item (Join-Path $env:COLAB_OUT $f) "results\rq2\$f" -Force
$sys = $Name.Split('-')[0]
foreach ($set in @('pool', 'test')) {
  foreach ($judge in @('gemini-3.8-flash', 'gpt-4.1-2025-04-14')) {
    "JUDGE $judge $Name $set" | Out-File $log -Append
    & $py 08_rq2.py evaluate --system $sys --model 'Qwen/Qwen2.5-3B-Instruct' --set $set --prompt template2 --judge-model $judge --no-faith --workers 8 *>> $log
  }
}
"DONE $Name $(Get-Date)" | Out-File $log -Append
