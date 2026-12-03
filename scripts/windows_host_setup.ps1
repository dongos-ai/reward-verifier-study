<#
.SYNOPSIS
    Read-only check of the Windows host for the rhp GPU environment (RTX 5070 Ti + WSL2 Ubuntu 24.04).

.DESCRIPTION
    Reports, and changes nothing unless -Apply is given:
      * Windows version and build (GPU access from WSL2 needs Windows 11, or Windows 10 21H2 = build 19044+)
      * the NVIDIA GPU and driver against the minimum for the CUDA 13 wheels (580.88; plan C: 576.02)
      * VRAM in use right now (the Windows desktop shares the 16 GB with the experiments)
      * virtualization, whether WSL is installed (and which kind), and the installed distributions
        (Ubuntu-24.04 must be WSL version 2)
      * host RAM and the recommended %UserProfile%\.wslconfig: memory = max(RAM/2, min(RAM - 6, 12)) GB
        (half the RAM, but 9-12 GB on a 15-24 GB host), swap, processors
      * free disk space on the drive that holds the WSL virtual disk and swap file
      * the current sleep and hibernate timeouts, and the powercfg commands that keep the PC awake during
        runs (printed, never executed)
    With -Apply it writes the recommended .wslconfig after backing up an existing file; settings in that
    file other than memory, swap and processors are kept. It never changes any other setting.
    Exit code: 0 when nothing FAILed, 1 otherwise. Details: docs/MAIN_PC_SETUP.md section 2.

.PARAMETER Apply
    Write the recommended .wslconfig. It takes effect after `wsl --shutdown`.

.PARAMETER MemoryGB
    Override the recommended WSL memory in GB (0 = recommend from the host RAM: max(RAM/2, min(RAM - 6, 12))).

.PARAMETER SwapGB
    Swap size in GB for .wslconfig (default 16, as docs/ENV_NOTES.md section 8 recommends).

.PARAMETER Processors
    Override the recommended number of logical processors for WSL (0 = all but two).

.PARAMETER WslConfigPath
    Location of .wslconfig (default %UserProfile%\.wslconfig). Only change it for testing.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\windows_host_setup.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\windows_host_setup.ps1 -Apply
#>
[CmdletBinding()]
param(
    [switch]$Apply,
    [ValidateRange(0, 4096)][int]$MemoryGB = 0,
    [ValidateRange(0, 4096)][int]$SwapGB = 16,
    [ValidateRange(0, 1024)][int]$Processors = 0,
    [string]$WslConfigPath = (Join-Path $env:USERPROFILE '.wslconfig')
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$MinDriver = [version]'580.88'       # first R580 Windows driver; CUDA 13.0 (docs/ENV_NOTES.md 3.4)
$MinDriverPlanC = [version]'576.02'  # CUDA 12.9 GA, enough for requirements/gpu.cu129.lock.txt (3.5)
# Disk, estimates (docs/RUNBOOK.md 1.2): scripts/preflight.py's thresholds plus the ~30 GB environment, which
# does not exist yet when this script runs.
$DiskPassGB = 190                    # whole plan: environment 30 + run outputs 124 + swap file 16 + margin 20
$DiskFailGB = 91                     # environment 30 + pilots and main grid with pruned checkpoints 45 + swap file 16
$OtherVramWarnMiB = 2048             # VRAM held by Windows apps before a run (docs/ENV_NOTES.md R8)

$script:Results = New-Object System.Collections.ArrayList
$Colors = @{ PASS = 'Green'; WARN = 'Yellow'; FAIL = 'Red'; INFO = 'Cyan' }

function Add-Result {
    param([string]$Status, [string]$Name, [string]$Detail, [string]$Remedy = '')
    [void]$script:Results.Add([pscustomobject]@{ Status = $Status; Name = $Name; Detail = $Detail; Remedy = $Remedy })
    Write-Host ('[{0}] {1,-16} {2}' -f $Status, $Name, $Detail) -ForegroundColor $Colors[$Status]
    if ($Remedy) { Write-Host ('       -> {0}' -f $Remedy) }
}

function Write-Section([string]$Title) {
    Write-Host ''
    Write-Host ('== {0}' -f $Title)
}

function Invoke-Native {
    # Run a console program and return its exit code and output lines. Windows PowerShell 5.1 turns
    # stderr lines into terminating errors under ErrorActionPreference=Stop, so relax it for the call.
    param([string]$Exe, [string[]]$Arguments)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $lines = & $Exe @Arguments 2>$null
        return [pscustomobject]@{ Code = $LASTEXITCODE; Text = (@($lines) -join "`n") -replace "`0", '' }
    } finally {
        $ErrorActionPreference = $previous
    }
}

function ConvertTo-NvidiaVersion([string]$WmiVersion) {
    # Win32_VideoController reports the driver as e.g. '32.0.15.8088'; NVIDIA calls that '580.88':
    # the last five digits of the last two fields, with a dot after the first three.
    $parts = $WmiVersion.Split('.')
    if ($parts.Count -lt 4) { return $null }
    $digits = $parts[2] + $parts[3]
    if ($digits.Length -lt 5) { return $null }
    $last5 = $digits.Substring($digits.Length - 5)
    return ('{0}.{1}' -f $last5.Substring(0, 3), $last5.Substring(3))
}

function Test-WindowsVersion {
    Write-Section 'Windows'
    $os = Get-CimInstance -ClassName Win32_OperatingSystem
    $build = [int]$os.BuildNumber
    $detail = '{0} (version {1}, build {2})' -f $os.Caption, $os.Version, $build
    if ($build -ge 22000) {
        Add-Result 'PASS' 'windows' $detail
    } elseif ($build -ge 19044) {
        Add-Result 'WARN' 'windows' $detail 'Windows 10 21H2+ supports GPUs in WSL2, but these docs assume Windows 11; keep Windows Update current.'
    } else {
        Add-Result 'FAIL' 'windows' $detail 'GPU access from WSL2 needs Windows 11 or Windows 10 21H2 (build 19044) or newer: update Windows first.'
    }
}

function Test-NvidiaGpu {
    Write-Section 'NVIDIA GPU and driver'
    $name = $null; $driver = $null; $totalMiB = $null; $usedMiB = $null
    $smi = Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue
    if ($smi) {
        $res = Invoke-Native $smi.Source @('--query-gpu=name,driver_version,memory.total,memory.used', '--format=csv,noheader,nounits')
        $first = ($res.Text -split "`n" | Where-Object { $_.Trim() } | Select-Object -First 1)
        if ($res.Code -eq 0 -and $first) {
            $fields = @($first.Split(',') | ForEach-Object { $_.Trim() })
            if ($fields.Count -ge 4) {
                $name = $fields[0]; $driver = $fields[1]
                $total = 0.0; $used = 0.0
                if ([double]::TryParse($fields[2], [ref]$total) -and [double]::TryParse($fields[3], [ref]$used)) {
                    $totalMiB = $total; $usedMiB = $used
                }
            }
        }
    }
    if (-not $driver) {
        $gpu = Get-CimInstance -ClassName Win32_VideoController | Where-Object { $_.Name -like '*NVIDIA*' } | Select-Object -First 1
        if ($gpu) { $name = $gpu.Name; $driver = ConvertTo-NvidiaVersion $gpu.DriverVersion }
    }
    if (-not $name) {
        Add-Result 'FAIL' 'gpu' 'no NVIDIA GPU found' 'install the current Game Ready or Studio driver for the RTX 5070 Ti from nvidia.com (or the NVIDIA app), reboot, re-run.'
        return
    }
    if ($name -like '*5070 Ti*') {
        Add-Result 'PASS' 'gpu' $name
    } else {
        Add-Result 'WARN' 'gpu' ('{0} (the plan and memory budgets assume an RTX 5070 Ti 16 GB)' -f $name) 'it can still work; redo the throughput and memory profiling of docs/RUNBOOK.md week 2.'
    }
    if (-not $driver) {
        Add-Result 'FAIL' 'driver' 'could not read the driver version' 'update the NVIDIA driver to 580.88 or newer, reboot, re-run.'
    } else {
        $v = [version]$driver
        if ($v -ge $MinDriver) {
            Add-Result 'PASS' 'driver' ('{0} (>= {1}: CUDA 13, requirements/gpu.lock.txt)' -f $driver, $MinDriver)
        } elseif ($v -ge $MinDriverPlanC) {
            Add-Result 'WARN' 'driver' ('{0} is older than {1}' -f $driver, $MinDriver) 'update to the current Game Ready or Studio driver (recommended). If you cannot, use Plan C inside WSL: bash scripts/setup_wsl.sh --cu129'
        } else {
            Add-Result 'FAIL' 'driver' ('{0} is too old (need >= {1}; Plan C needs >= {2})' -f $driver, $MinDriver, $MinDriverPlanC) 'update the NVIDIA driver (NVIDIA app or nvidia.com, Game Ready or Studio), reboot, re-run.'
        }
    }
    if ($null -ne $usedMiB) {
        $detail = '{0:N0} MiB of {1:N0} MiB in use right now' -f $usedMiB, $totalMiB
        if ($usedMiB -le $OtherVramWarnMiB) {
            Add-Result 'PASS' 'vram-in-use' $detail
        } else {
            Add-Result 'WARN' 'vram-in-use' $detail 'before a run close games, OBS, video players and browser tabs; turn off browser hardware acceleration; with an iGPU, plug the monitor into the motherboard.'
        }
    }
}

function Test-Virtualization {
    $cs = Get-CimInstance -ClassName Win32_ComputerSystem
    if ($cs.HypervisorPresent) {
        Add-Result 'PASS' 'virtualization' 'a hypervisor is running (needed by WSL2)'
        return
    }
    $cpu = Get-CimInstance -ClassName Win32_Processor | Select-Object -First 1
    if ($cpu.VirtualizationFirmwareEnabled) {
        Add-Result 'PASS' 'virtualization' 'enabled in firmware (wsl --install turns on the Virtual Machine Platform)'
    } else {
        Add-Result 'WARN' 'virtualization' 'CPU virtualization looks disabled in the UEFI/BIOS' 'enable Intel VT-x or AMD SVM in the UEFI setup if wsl --install reports a virtualization error.'
    }
}

function Get-WslState([bool]$VersionOk, [int]$StatusCode) {
    # 'store': "wsl --version" works (the Store WSL); 'inbox': only "wsl --status" works (the old in-box WSL);
    # 'missing': both fail. On a PC without WSL, wsl.exe is still there as a stub: "--version" exits 1 and
    # "--status" exits 50, both with "The Windows Subsystem for Linux is not installed".
    if ($VersionOk) { return 'store' }
    if ($StatusCode -eq 0) { return 'inbox' }
    return 'missing'
}

function Test-Wsl {
    Write-Section 'WSL'
    Test-Virtualization
    $wsl = Get-Command 'wsl.exe' -ErrorAction SilentlyContinue
    if (-not $wsl) {
        Add-Result 'WARN' 'wsl' 'wsl.exe not found: WSL is not installed yet' 'install it with the commands under "Next steps" below.'
        return
    }
    $previousUtf8 = $env:WSL_UTF8
    $env:WSL_UTF8 = '1'  # otherwise wsl.exe writes UTF-16 (this process only; restored below)
    try {
        $ver = Invoke-Native $wsl.Source @('--version')
        $match = [regex]::Match($ver.Text, ':\s*([0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?)')
        $versionOk = ($ver.Code -eq 0 -and $match.Success)
        $statusCode = 0
        if (-not $versionOk) { $statusCode = (Invoke-Native $wsl.Source @('--status')).Code }
        $state = Get-WslState $versionOk $statusCode
        if ($state -eq 'missing') {
            Add-Result 'WARN' 'wsl' ('WSL is not installed ("wsl --version" exit {0}, "wsl --status" exit {1})' -f $ver.Code, $statusCode) 'in an Administrator PowerShell: wsl --install -d Ubuntu-24.04, then reboot (docs/MAIN_PC_SETUP.md 2.4).'
            return
        }
        if ($state -eq 'store') {
            Add-Result 'PASS' 'wsl-version' ('WSL {0} (Store version; run "wsl --update" now and then)' -f $match.Groups[1].Value)
        } else {
            Add-Result 'WARN' 'wsl-version' 'the old in-box WSL ("wsl --status" works, "wsl --version" does not)' 'run "wsl --update" in an Administrator PowerShell (newer WSL fixes GPU issues, docs/ENV_NOTES.md R11).'
        }
        $list = Invoke-Native $wsl.Source @('--list', '--verbose')
        $distros = @()
        if ($list.Code -eq 0) {
            foreach ($line in ($list.Text -split "`n" | Select-Object -Skip 1)) {
                # '* Ubuntu-24.04    Running    2' (the star marks the default distribution)
                $fields = @(($line.Trim() -replace '^\*\s*', '') -split '\s+' | Where-Object { $_ })
                if ($fields.Count -ge 3) {
                    $distros += [pscustomobject]@{ Name = $fields[0]; State = $fields[1]; Version = $fields[$fields.Count - 1] }
                }
            }
        }
        if ($distros.Count -eq 0) {
            Add-Result 'WARN' 'distro' 'no WSL distribution installed' 'install Ubuntu 24.04 with the commands under "Next steps" below.'
            return
        }
        Write-Host ('       installed: {0}' -f (($distros | ForEach-Object { '{0} (WSL{1}, {2})' -f $_.Name, $_.Version, $_.State }) -join ', '))
        $ubuntu = @($distros | Where-Object { $_.Name -like 'Ubuntu-24.04*' })
        if ($ubuntu.Count -eq 0) {
            Add-Result 'WARN' 'distro' 'Ubuntu-24.04 is not installed' 'wsl --install -d Ubuntu-24.04 (see "Next steps").'
        } elseif ($ubuntu[0].Version -eq '2') {
            Add-Result 'PASS' 'distro' ('{0} runs as WSL2' -f $ubuntu[0].Name)
        } else {
            Add-Result 'FAIL' 'distro' ('{0} runs as WSL{1}: no GPU access' -f $ubuntu[0].Name, $ubuntu[0].Version) ('wsl --set-version {0} 2' -f $ubuntu[0].Name)
        }
    } finally {
        $env:WSL_UTF8 = $previousUtf8
    }
}

function Get-WslDiskDrive {
    # Read-only: where the Ubuntu-24.04 virtual disk lives (HKCU Lxss\<guid>\BasePath), else the drive
    # of %LOCALAPPDATA%, where WSL puts new distributions by default.
    $root = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss'
    if (Test-Path $root) {
        foreach ($key in Get-ChildItem -Path $root -ErrorAction SilentlyContinue) {
            $props = Get-ItemProperty -Path $key.PSPath -ErrorAction SilentlyContinue
            if ($props -and ($props.PSObject.Properties.Name -contains 'DistributionName') -and ($props.DistributionName -like 'Ubuntu-24.04*') -and ($props.PSObject.Properties.Name -contains 'BasePath')) {
                $base = $props.BasePath -replace '^\\\\\?\\', ''
                if ($base -match '^[A-Za-z]:') { return $base.Substring(0, 2).ToUpperInvariant() }
            }
        }
    }
    return (Split-Path -Qualifier $env:LOCALAPPDATA).ToUpperInvariant()
}

function Test-Disk {
    Write-Section 'Disk'
    $drive = Get-WslDiskDrive
    $disk = Get-CimInstance -ClassName Win32_LogicalDisk -Filter ("DeviceID='{0}'" -f $drive)
    if (-not $disk) {
        Add-Result 'WARN' 'disk' ('could not read drive {0}' -f $drive) ('check the free space in Explorer: the whole plan needs about {0} GB.' -f $DiskPassGB)
        return
    }
    $freeGB = [math]::Round($disk.FreeSpace / 1e9)
    $detail = '{0} GB free on {1} (holds the WSL virtual disk, which grows as runs are written, and the swap file)' -f $freeGB, $drive
    if ($freeGB -ge $DiskPassGB) {
        Add-Result 'PASS' 'disk' $detail
    } elseif ($freeGB -ge $DiskFailGB) {
        Add-Result 'WARN' 'disk' $detail ('the whole plan needs about {0} GB (environment 30, run outputs 124, swap file up to 16, margin 20); the pilots plus the main grid about 111 GB if the checkpoints/ of finished runs are deleted (docs/RUNBOOK.md 1.2).' -f $DiskPassGB)
    } else {
        Add-Result 'FAIL' 'disk' $detail ('free at least {0} GB on {1} before installing: below that not even the environment (30 GB), the pilots and the main grid with pruned checkpoints (45 GB) and the swap file (16 GB) fit.' -f $DiskFailGB, $drive)
    }
}

function Get-RecommendedWslMemoryGB([int]$RamGB) {
    # max(RAM/2, min(RAM - 6, 12)): half the RAM on a big host; on a 15-24 GB host 9-12 GB, so that the 1.5B
    # runs fit (scripts/preflight.py FAILs below 8 GiB) while Windows keeps at least 6 GB. memory=N GB shows
    # up inside WSL as about N - 0.4 GiB; tests/test_repo_hygiene.py checks that preflight's memory verdict
    # then equals Get-RamStatus for every host size.
    $half = [int][math]::Floor($RamGB / 2)
    $capped = [int][math]::Min($RamGB - 6, 12)
    return [int][math]::Max(2, [math]::Max($half, $capped))
}

function Get-RamStatus([int]$RamGB) {
    # 30 / 15 rather than 32 / 16: firmware and integrated graphics reserve part of the installed RAM
    if ($RamGB -ge 30) { return 'PASS' }
    if ($RamGB -ge 15) { return 'WARN' }
    return 'FAIL'
}

function Get-WslConfigRecommendation {
    $cs = Get-CimInstance -ClassName Win32_ComputerSystem
    $ramGB = [int][math]::Round($cs.TotalPhysicalMemory / 1GB)
    $logical = [int]$cs.NumberOfLogicalProcessors
    $memory = Get-RecommendedWslMemoryGB $ramGB
    if ($MemoryGB -gt 0) { $memory = $MemoryGB }
    $procs = [math]::Max(2, $logical - 2)
    if ($Processors -gt 0) { $procs = $Processors }
    return [pscustomobject]@{ RamGB = $ramGB; Logical = $logical; Memory = [int]$memory; Swap = $SwapGB; Processors = [int]$procs }
}

function Get-WslConfigLines([object]$Rec) {
    return @(
        ('memory={0}GB' -f $Rec.Memory),
        ('swap={0}GB' -f $Rec.Swap),
        ('processors={0}' -f $Rec.Processors)
    )
}

function Merge-WslConfig([string[]]$Existing, [string[]]$Settings) {
    # Keep every line of an existing .wslconfig, put our three keys right after the first [wsl2] header
    # and drop older memory/swap/processors lines of that section; add a [wsl2] section if there is none.
    $out = New-Object System.Collections.Generic.List[string]
    $section = ''
    $inserted = $false
    $marker = '# memory, swap and processors set by scripts/windows_host_setup.ps1 (rhp project)'
    foreach ($line in $Existing) {
        $trim = $line.Trim()
        if ($trim -eq $marker) { continue }
        if ($trim -match '^\[([^\]]+)\]') {
            $section = $Matches[1].Trim().ToLowerInvariant()
            $out.Add($line)
            if ($section -eq 'wsl2' -and -not $inserted) {
                $out.Add($marker)
                foreach ($s in $Settings) { $out.Add($s) }
                $inserted = $true
            }
            continue
        }
        if ($section -eq 'wsl2' -and $trim -match '^(memory|swap|processors)\s*=') { continue }
        $out.Add($line)
    }
    if (-not $inserted) {
        if ($out.Count -gt 0 -and $out[$out.Count - 1].Trim() -ne '') { $out.Add('') }
        $out.Add('[wsl2]')
        $out.Add($marker)
        foreach ($s in $Settings) { $out.Add($s) }
    }
    return ,$out.ToArray()
}

function Test-Memory {
    Write-Section 'Memory and .wslconfig'
    $rec = Get-WslConfigRecommendation
    $detail = '{0} GB RAM, {1} logical processors' -f $rec.RamGB, $rec.Logical
    $ramStatus = Get-RamStatus $rec.RamGB
    if ($ramStatus -eq 'PASS') {
        Add-Result 'PASS' 'ram' $detail
    } elseif ($ramStatus -eq 'WARN') {
        Add-Result 'WARN' 'ram' $detail ('workable but tight: WSL gets {0} GB and Windows the rest, so close other programs during runs and keep swap on; preflight WARNs about memory for the same reason.' -f $rec.Memory)
    } else {
        Add-Result 'FAIL' 'ram' $detail 'below 15 GB the 1.5B runs (two copies of the weights plus Python) are likely to run out of memory.'
    }
    $settings = Get-WslConfigLines $rec
    Write-Host ''
    Write-Host ('Recommended {0} (memory = max(RAM/2, min(RAM - 6, 12)) GB; -MemoryGB <n> overrides it):' -f $WslConfigPath)
    Write-Host '    [wsl2]'
    foreach ($s in $settings) { Write-Host ('    {0}' -f $s) }
    if (Test-Path -LiteralPath $WslConfigPath) {
        Write-Host ('Current {0}:' -f $WslConfigPath)
        foreach ($line in [System.IO.File]::ReadAllLines($WslConfigPath)) { Write-Host ('    {0}' -f $line) }
    } else {
        Write-Host ('Current {0}: none (WSL defaults: memory = 50% of RAM, swap = 25% of that)' -f $WslConfigPath)
    }
    if ($Apply) {
        $existing = @()
        if (Test-Path -LiteralPath $WslConfigPath) {
            $backup = '{0}.bak-{1}' -f $WslConfigPath, (Get-Date -Format 'yyyyMMdd-HHmmss')
            Copy-Item -LiteralPath $WslConfigPath -Destination $backup
            Write-Host ('Backed up the existing file to {0}' -f $backup)
            $existing = [System.IO.File]::ReadAllLines($WslConfigPath)
        }
        $merged = Merge-WslConfig $existing $settings
        # UTF-8 without a byte-order mark: WSL's parser does not expect one
        [System.IO.File]::WriteAllLines($WslConfigPath, $merged, (New-Object System.Text.UTF8Encoding($false)))
        Add-Result 'INFO' 'wslconfig' ('wrote {0}; it takes effect after "wsl --shutdown" (which stops every running WSL distro)' -f $WslConfigPath)
    } else {
        Write-Host 'Nothing written. Re-run with -Apply to write it (an existing file is backed up first).'
    }
}

function Get-AcTimeoutMinutes([string]$Setting) {
    # powercfg prints min, max, increment, then the current AC and DC values as 0x-hex seconds: take the
    # last two. Read-only; returns $null when the output cannot be parsed (for example another language).
    $res = Invoke-Native 'powercfg.exe' @('/query', 'SCHEME_CURRENT', 'SUB_SLEEP', $Setting)
    $hex = @([regex]::Matches($res.Text, '0x([0-9a-fA-F]{8})') | ForEach-Object { $_.Groups[1].Value })
    if ($res.Code -ne 0 -or $hex.Count -lt 2) { return $null }
    return [int]([Convert]::ToInt64($hex[$hex.Count - 2], 16) / 60)
}

function Show-Power {
    Write-Section 'Power (printed only; nothing is changed)'
    $standby = Get-AcTimeoutMinutes 'STANDBYIDLE'
    $hibernate = Get-AcTimeoutMinutes 'HIBERNATEIDLE'
    if ($null -eq $standby -or $null -eq $hibernate) {
        Add-Result 'INFO' 'power' 'could not read the current sleep / hibernate timeouts' 'note them in Settings > System > Power before changing anything.'
        $standby = '<minutes you noted>'; $hibernate = '<minutes you noted>'
    } else {
        $sleepText = if ($standby -eq 0) { 'never' } else { '{0} min' -f $standby }
        $hibernateText = if ($hibernate -eq 0) { 'never' } else { '{0} min' -f $hibernate }
        Add-Result 'INFO' 'power' ('plugged in: sleep after {0}, hibernate after {1} (0 = never)' -f $sleepText, $hibernateText)
    }
    Write-Host 'A sleeping PC suspends WSL and stalls or breaks a run. To keep it awake while plugged in'
    Write-Host '(these commands CHANGE your power plan; run them yourself, no admin rights needed):'
    Write-Host '    powercfg /change standby-timeout-ac 0'
    Write-Host '    powercfg /change hibernate-timeout-ac 0'
    Write-Host 'To restore the values you have now when the experiments are over:'
    Write-Host ('    powercfg /change standby-timeout-ac {0}' -f $standby)
    Write-Host ('    powercfg /change hibernate-timeout-ac {0}' -f $hibernate)
    Write-Host 'Also pause Windows Update during run weeks (Settings > Windows Update > Pause updates): a forced'
    Write-Host 'restart kills a run. The monitor may turn off; that does not affect WSL.'
}

function Show-NextSteps {
    Write-Section 'Next steps (docs/MAIN_PC_SETUP.md section 2)'
    Write-Host 'Install or update WSL and Ubuntu 24.04 (PowerShell as Administrator; reboot when asked):'
    Write-Host '    wsl --install -d Ubuntu-24.04'
    Write-Host '    wsl --update'
    Write-Host '    wsl --set-default-version 2'
    Write-Host '    wsl -l -v                      # Ubuntu-24.04 must show VERSION 2'
    Write-Host 'Then start "Ubuntu 24.04" from the Start menu once and create your Linux user.'
    Write-Host 'Write .wslconfig from a normal (not Administrator) PowerShell; after a reboot, cd back here first:'
    Write-Host ('    cd "{0}"' -f $PSScriptRoot)
    Write-Host '    powershell -ExecutionPolicy Bypass -File .\windows_host_setup.ps1 -Apply'
    Write-Host '    wsl --shutdown                 # then reopen Ubuntu'
    Write-Host 'Never install an NVIDIA driver inside Ubuntu: WSL uses this Windows driver.'
}

Write-Host 'rhp host check (read-only unless -Apply). Windows PowerShell' $PSVersionTable.PSVersion
Test-WindowsVersion
Test-NvidiaGpu
Test-Wsl
Test-Disk
Test-Memory
Show-Power
Show-NextSteps

$fails = @($script:Results | Where-Object { $_.Status -eq 'FAIL' })
$warns = @($script:Results | Where-Object { $_.Status -eq 'WARN' })
Write-Host ''
Write-Host ('== summary: {0} FAIL, {1} WARN' -f $fails.Count, $warns.Count)
if ($fails.Count -gt 0) {
    foreach ($f in $fails) { Write-Host ('   FAIL {0}: {1}' -f $f.Name, $f.Remedy) -ForegroundColor Red }
    exit 1
}
exit 0
