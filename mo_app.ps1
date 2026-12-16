# Mo app Residency Book nhu mot ung dung rieng (cua so khong thanh dia chi).
# Khoi dong Streamlit an (neu chua chay), doi san sang, mo cua so app.
# Dong cua so thi server VAN CHAY NGAM, nen lan mo sau gan nhu tuc thi. Tat han: nhap dup tat_app.bat.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$port = 8765
$url  = "http://localhost:$port"

function Test-Port {
  try { $c = New-Object Net.Sockets.TcpClient; $c.Connect('127.0.0.1', $port); $c.Close(); return $true } catch { return $false }
}
function Fail($msg) {
  [System.Windows.Forms.MessageBox]::Show($msg, 'Residency Book') | Out-Null
  exit 1
}

# Cửa sổ nhỏ "Đang mở..." hiện ngay khi nhấp đúp, để không phải đoán app có đang chạy không.
# Lần mở đầu sau khi bật máy thường lâu nhất (Python nạp thư viện từ ổ đĩa).
function Show-Splash {
  $f = New-Object System.Windows.Forms.Form
  $f.FormBorderStyle = 'None'; $f.StartPosition = 'CenterScreen'; $f.Size = New-Object Drawing.Size(360, 120)
  $f.BackColor = [Drawing.Color]::FromArgb(10, 15, 28); $f.TopMost = $true; $f.ShowInTaskbar = $false
  $t = New-Object System.Windows.Forms.Label
  $t.Text = 'AI RESIDENCY · NLP'; $t.ForeColor = [Drawing.Color]::FromArgb(56, 189, 248)
  $t.Font = New-Object Drawing.Font('Consolas', 9); $t.AutoSize = $true; $t.Location = New-Object Drawing.Point(24, 26)
  $m = New-Object System.Windows.Forms.Label
  $m.Text = 'Đang mở Sổ tay luyện thi...'; $m.ForeColor = [Drawing.Color]::FromArgb(219, 228, 240)
  $m.Font = New-Object Drawing.Font('Segoe UI', 12); $m.AutoSize = $true; $m.Location = New-Object Drawing.Point(22, 52)
  $f.Controls.Add($t); $f.Controls.Add($m)
  $f.Show(); [System.Windows.Forms.Application]::DoEvents()
  return $f
}

$server = $null
$splash = $null
if (-not (Test-Port)) {
  $splash = Show-Splash
  $stArgs = @('-m','streamlit','run','app\app.py','--server.port',"$port",'--server.headless','true','--browser.gatherUsageStats','false')
  $roots = @("$env:USERPROFILE\anaconda3", "$env:USERPROFILE\miniconda3", "$env:LOCALAPPDATA\anaconda3", "$env:LOCALAPPDATA\miniconda3", "C:\ProgramData\anaconda3", "C:\ProgramData\miniconda3")
  $py = $null
  foreach ($r in $roots) {
    $cand = Join-Path $r 'envs\residency-book\python.exe'
    if (Test-Path $cand) { $py = $cand; break }
  }
  if ($py) {
    $server = Start-Process -FilePath $py -ArgumentList $stArgs -WorkingDirectory $root -WindowStyle Hidden -PassThru
  } else {
    $conda = $null
    foreach ($r in $roots) {
      $cand = Join-Path $r 'condabin\conda.bat'
      if (Test-Path $cand) { $conda = $cand; break }
    }
    if (-not $conda) { Fail 'Khong tim thay moi truong residency-book. Hay chay setup.bat truoc.' }
    $cmd = "call `"$conda`" activate residency-book && python -m streamlit run app\app.py --server.port $port --server.headless true --browser.gatherUsageStats false"
    $server = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', $cmd -WorkingDirectory $root -WindowStyle Hidden -PassThru
  }
  $ok = $false
  for ($i = 0; $i -lt 240; $i++) {
    if (Test-Port) { $ok = $true; break }
    if ($server.HasExited) { break }
    [System.Windows.Forms.Application]::DoEvents()
    Start-Sleep -Milliseconds 250
  }
  if (-not $ok) { $splash.Close(); Fail 'App khong khoi dong duoc. Hay chay run_app.bat de xem loi.' }
}

$browsers = @(
  "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
  "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
  "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
  "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
  "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
)
$exe = $browsers | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) {
  if ($splash) { $splash.Close() }
  Start-Process $url
  exit 0
}
# Profile rieng de cua so la mot tien trinh doc lap, de biet khi nao nguoi dung dong app.
$profile = Join-Path $env:LOCALAPPDATA 'ResidencyBookApp'
$win = Start-Process -FilePath $exe -ArgumentList "--app=$url", "--user-data-dir=`"$profile`"", '--no-first-run', '--window-size=1400,900' -PassThru
if ($splash) { Start-Sleep -Milliseconds 1500; $splash.Close() }
$win.WaitForExit()
Start-Sleep -Seconds 2
# Dong het cua so con lai dung profile nay (Edge/Chrome co the tach tien trinh)
Get-CimInstance Win32_Process -Filter "Name='msedge.exe' OR Name='chrome.exe'" |
  Where-Object { $_.CommandLine -like '*ResidencyBookApp*' } | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force } catch {} }
# Server Streamlit duoc giu lai de lan mo sau khong phai khoi dong lai.
