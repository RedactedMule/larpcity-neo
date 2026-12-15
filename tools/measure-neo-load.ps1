# Optional one-second host samples for tools/neo_perf_report.py --load.
# Observe an already running session. This script starts no application.
# Live use requires the English Windows counter names below. A missing
# memory counter stays empty. Process bytes are a separate, nearby read.
[CmdletBinding(DefaultParameterSetName='Live')]
param(
  [Parameter(Mandatory)][string]$OutputCsv,
  [Parameter(ParameterSetName='Live')][ValidateRange(1,86400)][int]$Samples = 3600,
  [ValidateNotNullOrEmpty()][string]$NeoInstance = 'larp',
  [string[]]$ExtraBuildInstances = @(),
  # Reprocess saved Get-Counter sets without accessing live counters or processes.
  [Parameter(Mandatory,ParameterSetName='Replay')][object[]]$CounterSets,
  [Parameter(Mandatory,ParameterSetName='Replay')][ValidateRange(1,65536)][int]$LogicalProcessors
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $OutputCsv) { throw 'Output file already exists' }
$workers = @('cl','clang','clang-cl','clang++','cc1','cc1plus','ld','lld','lld-link','link','c1xx',
             'rustc','cargo','ninja','msbuild','cmake','csc','shadercompileworker','dxc') + $ExtraBuildInstances
$live = $PSCmdlet.ParameterSetName -eq 'Live'
if ($live) { $LogicalProcessors = [Environment]::ProcessorCount }

function Get-NeoSampleSet {
  if (!$live) { $CounterSets; return }
  Get-Counter -Counter '\Processor(_Total)\% Processor Time','\Process(*)\% Processor Time',
    '\Memory\Available MBytes','\Memory\Committed Bytes','\Memory\Commit Limit','\Memory\Pages Input/sec' `
    -SampleInterval 1 -MaxSamples $Samples -ErrorAction SilentlyContinue
}

function Get-NeoProcessMemory {
  # WorkingSet64 includes shared pages. PrivateMemorySize64 counts committed
  # private bytes, including nonresident pages. Never add these values.
  $matchesByName = [Diagnostics.Process]::GetProcessesByName($NeoInstance)
  try {
    if ($matchesByName.Length -eq 1) {
      $p = $matchesByName[0]
      [pscustomobject]@{ Id=$p.Id; WorkingSet64=$p.WorkingSet64; PrivateMemorySize64=$p.PrivateMemorySize64 }
    }
  } catch [InvalidOperationException] {
    # The process exited between the two samples.
  } catch [ComponentModel.Win32Exception] {
    # This session does not provide process memory details.
  } finally {
    foreach ($p in $matchesByName) { $p.Dispose() }
  }
}

function ConvertTo-NeoLoadSample($set) {
  $neo = $build = 0.0
  $cpu = $mem = $committed = $limit = $pageReads = $process = $null
  $seen = $workerCount = $neoCount = 0
  foreach ($sample in $set.CounterSamples) {
    if ($sample.Status -notin 0,1) { continue }
    $v = [double]$sample.CookedValue
    if ($v -lt 0 -or [double]::IsNaN($v) -or [double]::IsInfinity($v)) { continue }
    switch -Wildcard ($sample.Path) {
      '*\processor(_total)\% processor time' { $cpu = $v }
      '*\memory\available mbytes' { $mem = $v }
      '*\memory\committed bytes' { $committed = [long]$v }
      '*\memory\commit limit' { if ($v -gt 0) { $limit = [long]$v } }
      '*\memory\pages input/sec' { $pageReads = [math]::Round($v,2) }
      '*\process(*)\% processor time' {
        $seen++
        $name = $sample.InstanceName -replace '#[0-9]+$',''
        if ($name -eq $NeoInstance) { $neo += $v/$LogicalProcessors; $neoCount++ }
        elseif ($workers -contains $name) { $build += $v/$LogicalProcessors; $workerCount++ }
      }
    }
  }
  if ($null -eq $cpu -or $null -eq $mem -or !$seen) { return }
  if ($neoCount -eq 1) {
    if ($live) { $process = Get-NeoProcessMemory }
    elseif ($set.PSObject.Properties['ProcessMemory']) { $process = $set.ProcessMemory }
  }
  [pscustomobject]@{
    utc=$set.Timestamp.ToUniversalTime().ToString('o')
    total_pct=[math]::Round($cpu,2)
    neo_pct=[math]::Round($neo,2)
    build_pct=[math]::Round($build,2)
    outside_neo_pct=[math]::Round([math]::Max(0.0,$cpu-$neo),2)
    available_mb=$mem
    neo_instances=$neoCount
    compiler_instances=$workerCount
    committed_bytes=$committed
    commit_limit_bytes=$limit
    pages_input_per_sec=$pageReads
    neo_pid= $(if ($null -ne $process) { $process.Id })
    neo_working_set_bytes= $(if ($null -ne $process) { $process.WorkingSet64 })
    neo_private_bytes= $(if ($null -ne $process) { $process.PrivateMemorySize64 })
  }
}

$ok = 0
Get-NeoSampleSet | ForEach-Object {
  $row = ConvertTo-NeoLoadSample $_
  if ($null -ne $row) {
    if (!$ok) { $row | Export-Csv -LiteralPath $OutputCsv -NoClobber -NoTypeInformation -Encoding utf8 }
    else { $row | Export-Csv -LiteralPath $OutputCsv -Append -NoTypeInformation -Encoding utf8 }
    $ok++
  }
}
if (!$ok) { throw 'No usable Windows counter samples. Check permissions and counter names.' }
