param(
    [Parameter(Mandatory=$true)][string]$Engine,
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][string]$EngineRevision,
    [Parameter(Mandatory=$true)][string]$BuildConfiguration,
    [Parameter(Mandatory=$true)][string]$ModelRevision,
    [string[]]$ModelShards = @(),
    [ValidateSet(1,2,3)][int]$LoopDepth = 1,
    [string]$LoopAdapter,
    [string]$AdapterRevision,
    [ValidateSet('f16','q8')][string]$Kv = 'f16',
    [int]$Context = 131072
)

$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath $Engine -PathType Leaf)) { throw 'Engine executable not found.' }
if (!(Test-Path -LiteralPath $Model -PathType Leaf)) { throw 'Model shard not found.' }
if ($LoopDepth -eq 1 -and $LoopAdapter) { throw 'T=1 does not take an adapter.' }
if ($LoopDepth -gt 1 -and (!$LoopAdapter -or !$AdapterRevision)) { throw 'T=2 and T=3 require an adapter path and revision.' }
if ($LoopDepth -gt 1 -and !(Test-Path -LiteralPath $LoopAdapter -PathType Container)) { throw 'Adapter directory not found.' }
if ($Context -lt 131072) { throw 'The primary run requires at least 131072 context slots.' }
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$shards = @($Model) + @($ModelShards) | Select-Object -Unique
$modelHashes = @($shards | ForEach-Object {
    if (!(Test-Path -LiteralPath $_ -PathType Leaf)) { throw "Model shard not found: $_" }
    $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $_
    @{ path=$hash.Path; sha256=$hash.Hash }
})
$adapterHashes = @()
if ($LoopDepth -gt 1) {
    $adapterFiles = @(Get-ChildItem -LiteralPath $LoopAdapter -File | Sort-Object Name)
    if (!$adapterFiles.Count) { throw 'Adapter directory is empty.' }
    $adapterHashes = @($adapterFiles | ForEach-Object {
        $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName
        @{ path=$hash.Path; sha256=$hash.Hash }
    })
}
$prefix = if ($Kv -eq 'f16') { "t$LoopDepth" } else { "t$LoopDepth-$Kv" }
$raw = Join-Path $Output "$prefix-raw.json"
$log = Join-Path $Output "$prefix.log"
$summaryPath = Join-Path $Output "$prefix-summary.json"
if ((Test-Path -LiteralPath $raw) -or (Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath $summaryPath)) {
    throw "Output files for $prefix already exist. Choose a new output directory."
}
$mutex = [Threading.Mutex]::new($false, 'Global\Strata.Inkling2Mini.GpuBenchmark')
$locked = $false
$previousCache = $env:XDG_CACHE_HOME
try {
    $locked = $mutex.WaitOne(0)
    if (!$locked) { throw 'Another benchmark holds the GPU mutex.' }
    # cache_dir() appends rusting_strata to XDG_CACHE_HOME. Give each arm a
    # fresh directory for learned expert placement, calibration and cubins.
    $cache = Join-Path (Resolve-Path -LiteralPath $Output).Path "$prefix-cache"
    if (Test-Path -LiteralPath $cache) { throw "Existing cache for $prefix. Choose a fresh output directory." }
    New-Item -ItemType Directory -Path $cache | Out-Null
    $env:XDG_CACHE_HOME = $cache
    # Separate rows retain each repetition in the engine JSON. The first row
    # at each length is warm-up and is excluded from the summary.
    $inputLengths = if ($Context -eq 131072) {
        @(1024,4096,32768,65536,130944)
    } else {
        @($Context - 128)
    }
    $lengths = foreach ($length in $inputLengths) {
        $repetitions = if ($length -le 4096) { 6 } else { 4 }
        for ($i = 0; $i -lt $repetitions; $i++) { $length }
    }
    $arguments = @('bench','--model',$Model,'--gpu','--backend','cuda',
        '--ctx',"$Context",'--kv',$Kv,'--threads','6','--mtp','0',
        '--chunk','4096','--vram-margin','512','--arena','--prefill-cpu',
        '--pp',($lengths -join ','),'--tg','128','--reps','1','--json-out',$raw)
    if ($LoopDepth -gt 1) { $arguments += @('--loop-adapter',$LoopAdapter,'--loop-depth',"$LoopDepth") }
    & $Engine @arguments 2>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { throw "Benchmark exited $LASTEXITCODE. See $log." }
    $result = Get-Content -LiteralPath $raw -Raw | ConvertFrom-Json
    if ($result.schema -ne 'strata.bench.v1' -or $result.backend -ne 'cuda' -or
        $result.ctx -ne $Context -or $result.kv -ne $Kv -or $result.mtp -ne 0 -or
        $result.results.Count -ne $lengths.Count) { throw 'Unexpected benchmark configuration or row count.' }
    $summary = foreach ($length in $inputLengths) {
        $group = @($result.results | Where-Object { $_.pp -eq $length } | Select-Object -Skip 1)
        $expected = if ($length -le 4096) { 5 } else { 3 }
        if ($group.Count -ne $expected) { throw "Expected $expected measured rows at $length, got $($group.Count)." }
        $prefill = @($group | ForEach-Object { $_.prefill_tok_s.mean } | Sort-Object)
        $decode = @($group | ForEach-Object { $_.decode_tok_s.mean } | Sort-Object)
        if (@($prefill + $decode | Where-Object { $_ -isnot [ValueType] -or ![double]::IsFinite([double]$_) -or $_ -le 0 }).Count) { throw "Invalid rates at $length." }
        $middle = [int][Math]::Floor($group.Count / 2)
        [ordered]@{ input_tokens=$length; samples=$group.Count;
            prefill_tok_s=@{ min=$prefill[0]; median=$prefill[$middle]; max=$prefill[-1]; values=$prefill };
            decode_tok_s=@{ min=$decode[0]; median=$decode[$middle]; max=$decode[-1]; values=$decode } }
    }
    $memoryPattern = 'GPU memory: (\d+) MB for weights and state \(KV (\d+) MB for (\d+) tokens, prefill (\d+) MB\), (\d+) of (\d+) experts on the GPU in (\d+) MB'
    $memoryRows = @(Select-String -LiteralPath $log -Pattern $memoryPattern)
    if ($memoryRows.Count -ne 1) { throw "Expected one GPU memory report in $log." }
    $fields = $memoryRows[0].Matches[0].Groups
    $memory = [ordered]@{
        weights_and_state_mib=[int]$fields[1].Value; kv_mib=[int]$fields[2].Value
        context_tokens=[int]$fields[3].Value; prefill_mib=[int]$fields[4].Value
        gpu_experts=[int]$fields[5].Value; total_experts=[int]$fields[6].Value
        gpu_expert_mib=[int]$fields[7].Value
    }
    if ($memory.context_tokens -ne $Context) { throw 'GPU memory report has unexpected context capacity.' }
    $gpu = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'Unable to query GPU identity.' }
    [ordered]@{ schema='looped-qwen4.baseline.v1'; workload='built-in repeated prose';
        cache_initialization='empty per arm'; requested_output_tokens=128; actual_output_tokens=$null;
        engine_sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $Engine).Hash;
        engine_revision=$EngineRevision; build_configuration=$BuildConfiguration;
        model_revision=$ModelRevision; model_shards=$modelHashes;
        adapter_revision=$AdapterRevision; adapter_files=$adapterHashes; loop_depth=$LoopDepth;
        os=[System.Runtime.InteropServices.RuntimeInformation]::OSDescription;
        cpu=(Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name); gpu=$gpu;
        context=$Context; kv=$Kv; threads=6; mtp=0; startup_gpu_memory=$memory; rows=@($summary) } |
        ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $summaryPath
} finally {
    $env:XDG_CACHE_HOME = $previousCache
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
