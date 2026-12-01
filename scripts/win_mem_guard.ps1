# RAM watchdog (Windows side): every 10 s, if Windows free physical memory < $MinGB, stop the WSL chain and sweeps.
param([double]$MinGB = 6)
$log = "$env:USERPROFILE\indicspec_win_mem_guard.log"
"$(Get-Date -Format s) win_mem_guard start (min $MinGB GB)" | Out-File -Append $log
while ($true) {
  $free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
  if ($free -lt $MinGB) {
    "$(Get-Date -Format s) LOW RAM: $([math]::Round($free,1)) GB free -> stopping WSL jobs" | Out-File -Append $log
    wsl.exe -d Ubuntu-24.04 -- bash "/mnt/c/Users/Pratyush Dixit/Desktop/Inference/scripts/stop_chain.sh"
    break
  }
  $alive = wsl.exe -d Ubuntu-24.04 -- bash -c "test -f ~/.cache/indicspec/chain.pid && echo yes"
  if ($alive -ne "yes") { break }
  Start-Sleep -Seconds 10
}
"$(Get-Date -Format s) win_mem_guard end" | Out-File -Append $log
