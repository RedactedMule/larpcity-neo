# Synthetic samples only. Do not start a sampling session for this test.
param([Parameter(Mandatory)][string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$tool = Join-Path (Split-Path -Parent $PSScriptRoot) 'tools/measure-neo-load.ps1'
$csv = Join-Path $OutputDirectory 'synthetic-neo-load.csv'

function New-NeoCounter([string]$path, [double]$value, [string]$instance = '', [int]$status = 0) {
  [pscustomobject]@{Path="\\pc\$path"; CookedValue=$value; InstanceName=$instance; Status=$status}
}

function New-NeoCounterSet([int]$second, [object[]]$entries) {
  [pscustomobject]@{
    Timestamp=[datetime]::new(2026,1,1,0,0,$second,[DateTimeKind]::Utc)
    CounterSamples=$entries
    ProcessMemory=[pscustomobject]@{Id=123;WorkingSet64=7GB;PrivateMemorySize64=10GB}
  }
}

$base = @(
  New-NeoCounter 'Processor(_Total)\% Processor Time' 40
  New-NeoCounter 'Memory\Available MBytes' 258
  New-NeoCounter 'Process(larp)\% Processor Time' 120 'larp' 1
  New-NeoCounter 'Process(cl#2)\% Processor Time' 8 'cl#2'
  New-NeoCounter 'Process(extra)\% Processor Time' 16 'extra'
  New-NeoCounter 'Process(ninja)\% Processor Time' 800 'ninja' 3
)
$extra = @(
  New-NeoCounter 'Memory\Committed Bytes' 45GB
  New-NeoCounter 'Memory\Commit Limit' 48GB
  New-NeoCounter 'Memory\Pages Input/sec' 42.5
)
$other = New-NeoCounter 'Process(larp#1)\% Processor Time' 40 'larp#1'
$sets = @(
  New-NeoCounterSet 1 ($base+$extra)
  New-NeoCounterSet 2 ($base+$other)
  New-NeoCounterSet 3 $extra
  New-NeoCounterSet 4 ($base + (New-NeoCounter 'Memory\Commit Limit' 0))
)
& $tool -OutputCsv $csv -CounterSets $sets -LogicalProcessors 8 -ExtraBuildInstances 'extra'
$rows = @(Import-Csv -LiteralPath $csv)
if ($rows.Count -ne 3) { throw 'Incomplete system samples must be skipped' }
$r = $rows[0]
if ($r.utc -ne '2026-01-01T00:00:01.0000000Z' -or $r.available_mb -ne '258' -or
    $r.neo_pct -ne '15' -or $r.build_pct -ne '3' -or $r.outside_neo_pct -ne '25' -or
    $r.neo_instances -ne '1' -or $r.compiler_instances -ne '2') { throw 'CPU counts or UTC' }
if ([long]$r.commit_limit_bytes - [long]$r.committed_bytes -ne 3GB -or $r.neo_pid -ne '123' -or
    [long]$r.neo_working_set_bytes -ne 7GB -or [long]$r.neo_private_bytes -ne 10GB -or
    [double]$r.pages_input_per_sec -ne 42.5) { throw 'Wrong memory counters' }
if ($rows[1].neo_instances -ne '2' -or $rows[1].neo_pct -ne '20' -or $rows[1].neo_pid -or
    $rows[1].neo_working_set_bytes -or $rows[1].neo_private_bytes -or $rows[1].committed_bytes -or
    $rows[1].commit_limit_bytes -or $rows[2].commit_limit_bytes) { throw 'Ambiguous or missing counts' }
$before = (Get-FileHash -LiteralPath $csv).Hash
try {
  & $tool -OutputCsv $csv -CounterSets $sets -LogicalProcessors 8
  throw 'Expected existing-file refusal'
} catch {
  if ($_.Exception.Message -ne 'Output file already exists') { throw }
}
if ((Get-FileHash -LiteralPath $csv).Hash -ne $before) { throw 'Existing samples changed' }
Write-Output 'Synthetic CPU and memory samples passed, including ambiguous processes and output preservation.'
