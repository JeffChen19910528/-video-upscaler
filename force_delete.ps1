#Requires -Version 5.0
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$FilePaths = @()
)

$host.UI.RawUI.WindowTitle = "Force Delete Locked Files"

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  Force Release and Delete Locked Files"     -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

function Exit-WithPause([int]$Code) {
    Write-Host ""
    Read-Host "Press Enter to exit" | Out-Null
    exit $Code
}

# -- Step 1: Pick files if none were passed ----------------------------------
if ($FilePaths.Count -eq 0) {
    Write-Host "[1/3] Opening file picker..." -ForegroundColor Yellow
    Add-Type -AssemblyName System.Windows.Forms
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Title       = "Select locked files to force-delete  (Ctrl = multi-select)"
    $dlg.Multiselect = $true
    $dlg.Filter      = "Video files (*.mp4;*.mkv;*.avi;*.mov;*.wmv)|*.mp4;*.mkv;*.avi;*.mov;*.wmv|All files (*.*)|*.*"
    $dlg.InitialDirectory = $PSScriptRoot

    if ($dlg.ShowDialog() -ne "OK" -or $dlg.FileNames.Count -eq 0) {
        Write-Host "      No files selected." -ForegroundColor Gray
        Exit-WithPause 0
    }
    $FilePaths = $dlg.FileNames
}

# Only existing regular files are accepted; never folders.
$targets = @()
foreach ($p in $FilePaths) {
    if (Test-Path -LiteralPath $p -PathType Leaf) {
        $targets += (Resolve-Path -LiteralPath $p).ProviderPath
    } else {
        Write-Host "  [SKIP]    $p  (not an existing file)" -ForegroundColor DarkGray
    }
}
if ($targets.Count -eq 0) { Exit-WithPause 0 }

# -- Step 2: Find only the processes that belong to this tool or these files --
$all = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
$script = [regex]::Escape((Join-Path $PSScriptRoot "upscale.py"))

$roots = @($all | Where-Object {
    $cmd = $_.CommandLine
    if (-not $cmd) { return $false }
    if ($_.Name -match '^(python|pythonw|py)(\d[\d.]*)?\.exe$') { return $cmd -match $script }
    if ($_.Name -match '^(ffmpeg|ffprobe)\.exe$') {
        foreach ($t in $targets) {
            if ($cmd.IndexOf($t, [StringComparison]::OrdinalIgnoreCase) -ge 0) { return $true }
        }
    }
    return $false
})

# Include ffmpeg children of a matched upscale.py process.
$rootIds = @($roots | ForEach-Object { $_.ProcessId })
$children = @($all | Where-Object {
    $_.Name -match '^(ffmpeg|ffprobe)\.exe$' -and
    $rootIds -contains $_.ParentProcessId -and
    $rootIds -notcontains $_.ProcessId
})
$victims = @($roots) + @($children)

Write-Host ""
Write-Host "Files to PERMANENTLY delete (no Recycle Bin):" -ForegroundColor Yellow
$targets | ForEach-Object { Write-Host "      $_" }
if ($victims.Count -gt 0) {
    Write-Host "Processes to stop:" -ForegroundColor Yellow
    $victims | ForEach-Object { Write-Host "      $($_.Name)  (PID $($_.ProcessId))" }
}
Write-Host ""
if ((Read-Host "Continue? (y/N)") -notmatch '^[yY]$') {
    Write-Host "      Cancelled. Nothing was changed." -ForegroundColor Gray
    Exit-WithPause 0
}

if ($victims.Count -gt 0) {
    Write-Host "[2/3] Stopping processes..." -ForegroundColor Yellow
    $victims | ForEach-Object { Stop-Process -Id ([int]$_.ProcessId) -Force -ErrorAction SilentlyContinue }
    Write-Host "      Waiting 3 s for OS to release file handles..."
    Start-Sleep -Seconds 3
}

# -- Step 3: Delete (retry x5, then offer deletion on reboot) ----------------
Write-Host ""
Write-Host "[3/3] Deleting $($targets.Count) file(s)..." -ForegroundColor Yellow
Write-Host ""

# MoveFileEx for the reboot-deletion fallback
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public class Kernel32 {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    public static extern bool MoveFileEx(string src, IntPtr dst, int flags);
}
'@ -ErrorAction SilentlyContinue

$ok = 0; $reboot = 0; $fail = 0

foreach ($path in $targets) {
    $name = [IO.Path]::GetFileName($path)
    $deleted = $false
    for ($i = 1; $i -le 5; $i++) {
        try {
            Remove-Item -LiteralPath $path -Force -ErrorAction Stop
            $deleted = $true
            break
        } catch {
            if ($i -lt 5) {
                Write-Host "  attempt $i failed, retrying..." -ForegroundColor DarkGray
                Start-Sleep -Seconds 1
            }
        }
    }

    if ($deleted) {
        Write-Host "  [OK]      $name" -ForegroundColor Green
        $ok++
        continue
    }

    if ((Read-Host "  $name is still locked. Delete it on next reboot? (y/N)") -match '^[yY]$' -and
        [Kernel32]::MoveFileEx($path, [IntPtr]::Zero, 4)) {   # 4 = MOVEFILE_DELAY_UNTIL_REBOOT
        Write-Host "  [REBOOT]  $name" -ForegroundColor Yellow
        $reboot++
    } else {
        Write-Host "  [FAIL]    $name" -ForegroundColor Red
        Write-Host "            -> scheduling on reboot requires running force_delete.bat as Administrator" -ForegroundColor DarkRed
        $fail++
    }
}

# -- Summary -----------------------------------------------------------------
Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  OK: $ok   Scheduled(reboot): $reboot   Failed: $fail" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Exit-WithPause 0
