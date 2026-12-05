param(
    [Parameter(Mandatory=$true)][int]$EnginePid,
    [Parameter(Mandatory=$true)][string]$Output
)

# Sample a single live process through its lifetime. WDDM exposes per-process
# allocations even when nvidia-smi cannot report process memory on Windows.
$ErrorActionPreference = 'Stop'
$process = Get-Process -Id $EnginePid
$start = $process.StartTime.ToUniversalTime()
$clock = [Diagnostics.Stopwatch]::StartNew()
$previousTime = $clock.Elapsed.TotalSeconds
$previousCpu = $process.TotalProcessorTime.TotalSeconds
$counters = @(
    "\GPU Process Memory(pid_${EnginePid}_*)\Dedicated Usage",
    "\GPU Process Memory(pid_${EnginePid}_*)\Shared Usage",
    '\Memory\Committed Bytes',
    '\Memory\Pages Input/sec',
    '\Memory\Pages Output/sec'
)
$path = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$stream = [IO.File]::Open($path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
$writer = [IO.StreamWriter]::new($stream)
$writer.AutoFlush = $true
try {
    while (!$process.HasExited) {
        $errorsSeen = @()
        $count = Get-Counter -Counter $counters -ErrorAction SilentlyContinue -ErrorVariable errorsSeen
        $process.Refresh()
        if ($process.HasExited) { break }
        $cpu = $process.TotalProcessorTime.TotalSeconds
        $now = $clock.Elapsed.TotalSeconds
        $samples = @($count.CounterSamples | Where-Object { $_.Status -eq 0 })
        $row = [ordered]@{
            timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
            pid = $EnginePid
            process_start_utc = $start.ToString('o')
            cpu_core_equivalents = ($cpu - $previousCpu) / ($now - $previousTime)
            logical_processors = [Environment]::ProcessorCount
            rss_bytes = $process.WorkingSet64
            lifetime_peak_rss_bytes = $process.PeakWorkingSet64
            private_bytes = $process.PrivateMemorySize64
            counter_errors = @($errorsSeen | ForEach-Object { $_.ToString() })
        }
        foreach ($entry in @(
            @('wddm_dedicated_bytes','\dedicated usage'),
            @('wddm_shared_bytes','\shared usage'),
            @('system_committed_bytes','\committed bytes'),
            @('system_pages_in_per_second','\pages input/sec'),
            @('system_pages_out_per_second','\pages output/sec')
        )) {
            $values = @($samples | Where-Object { $_.Path.EndsWith($entry[1],[StringComparison]::OrdinalIgnoreCase) })
            $row[$entry[0]] = if ($values.Count) { ($values | Measure-Object -Property CookedValue -Sum).Sum } else { $null }
        }
        $writer.WriteLine(($row | ConvertTo-Json -Depth 3 -Compress))
        $previousCpu = $cpu
        $previousTime = $now
        Start-Sleep -Milliseconds 1200
    }
} finally {
    $writer.Dispose()
    $process.Dispose()
}
