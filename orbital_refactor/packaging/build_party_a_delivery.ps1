param(
    [string]$Version = "1.0.0-rc5"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ReleaseDir = Join-Path $ProjectRoot "release"
$DeliveryName = "PartyAOrbitalEstimator-Delivery-$Version"
$StageRoot = Join-Path $ProjectRoot "build\party_a_delivery_package_slim"
$DeliveryRoot = Join-Path $StageRoot $DeliveryName
$Archive = Join-Path $ReleaseDir "$DeliveryName.zip"
$Checksum = "$Archive.sha256"
$ManifestPath = Join-Path $PSScriptRoot `
    "party_a_runtime_source_manifest.txt"

Push-Location $ProjectRoot
try {
    if (Test-Path -LiteralPath $StageRoot) {
        Remove-Item -LiteralPath $StageRoot -Recurse -Force
    }
    New-Item -ItemType Directory -Force $DeliveryRoot | Out-Null

    $RuntimeSources = @(
        Get-Content -LiteralPath $ManifestPath -Encoding UTF8 |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    )
    foreach ($RelativePath in $RuntimeSources) {
        $Source = Join-Path $ProjectRoot $RelativePath
        if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) {
            throw "Runtime source is missing: $Source"
        }
        $Destination = Join-Path $DeliveryRoot $RelativePath
        New-Item -ItemType Directory -Force `
            (Split-Path -Parent $Destination) | Out-Null
        if ((Split-Path -Leaf $Destination) -eq "__init__.py") {
            '"""Runtime package."""' |
                Set-Content -LiteralPath $Destination -Encoding ASCII
        }
        else {
            Copy-Item -LiteralPath $Source -Destination $Destination
        }
    }

    foreach ($File in @(
        "DELIVERY_README_zh.md",
        "requirements-party-a-runtime.txt",
        "run_party_a.bat",
        "run_party_a.sh",
        "run_party_a_fixed.py"
    )) {
        Copy-Item -LiteralPath $File -Destination `
            (Join-Path $DeliveryRoot $File)
    }
    New-Item -ItemType Directory -Force `
        (Join-Path $DeliveryRoot "docs") | Out-Null
    Copy-Item -LiteralPath "docs\party_a_batch_interface_zh.md" `
        -Destination (Join-Path $DeliveryRoot `
            "docs\party_a_batch_interface_zh.md")

    New-Item -ItemType Directory -Force `
        (Join-Path $DeliveryRoot "input") | Out-Null
    Copy-Item -LiteralPath "input\README.txt" -Destination `
        (Join-Path $DeliveryRoot "input\README.txt")
    $SourceInput = Join-Path $ProjectRoot "input\input.json"
    if (-not (Test-Path -LiteralPath $SourceInput -PathType Leaf)) {
        throw "Delivery input is missing: $SourceInput"
    }
    Copy-Item -LiteralPath $SourceInput -Destination `
        (Join-Path $DeliveryRoot "input\input.json")

    $OutputDirectory = Join-Path $DeliveryRoot "output"
    New-Item -ItemType Directory -Force $OutputDirectory | Out-Null
    @(
        "Run run_party_a.sh or run_party_a.bat."
        "Successful results are written directly into this directory."
    ) | Set-Content -Encoding UTF8 (Join-Path $OutputDirectory "README.txt")

    $Commit = (& git rev-parse HEAD).Trim()
    $BuildTime = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    @(
        "product=Party A Orbital Estimator Runtime Delivery"
        "version=$Version"
        "git_commit=$Commit"
        "platform=source-runtime"
        "runtime_source_file_count=$($RuntimeSources.Count)"
        "built_at_utc=$BuildTime"
    ) | Set-Content -Encoding UTF8 `
        (Join-Path $DeliveryRoot "DELIVERY_VERSION.txt")

    New-Item -ItemType Directory -Force $ReleaseDir | Out-Null
    if (Test-Path -LiteralPath $Archive) {
        Remove-Item -LiteralPath $Archive -Force
    }
    if (Test-Path -LiteralPath $Checksum) {
        Remove-Item -LiteralPath $Checksum -Force
    }
    Compress-Archive -Path $DeliveryRoot -DestinationPath $Archive `
        -CompressionLevel Optimal
    $Hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Archive).Hash
    "$Hash  $(Split-Path -Leaf $Archive)" |
        Set-Content -Encoding ASCII $Checksum
    Write-Host "Delivery archive ready: $Archive"
    Write-Host "Runtime source files: $($RuntimeSources.Count)"
    Write-Host "SHA256: $Hash"
}
finally {
    Pop-Location
}
