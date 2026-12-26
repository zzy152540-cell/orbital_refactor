param(
    [string]$Version = "1.0.0-rc1"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$StageRoot = Join-Path $ProjectRoot "build\party_a_source_package"
$PackageName = "PartyAOrbitalEstimator-Source-$Version"
$PackageRoot = Join-Path $StageRoot $PackageName
$ReleaseDir = Join-Path $ProjectRoot "release"
$Archive = Join-Path $ReleaseDir "$PackageName.zip"
$Checksum = "$Archive.sha256"

$SourceDirectories = @(
    "adapters",
    "brain_inspired",
    "configs",
    "cooperative",
    "examples",
    "experiments",
    "exporters",
    "interfaces",
    "input",
    "orbital_core",
    "packaging",
    "pipelines",
    "scenarios",
    "tracking",
    "visualization"
)
$TopLevelFiles = @(
    ".gitignore",
    "DELIVERY_README_zh.md",
    "pyproject.toml",
    "README.md",
    "requirements-party-a-runtime.txt",
    "requirements.txt",
    "requirements-build.txt",
    "requirements-party-a-build.txt",
    "requirements-test.txt",
    "requirements-visualization.txt"
    "run_party_a.bat",
    "run_party_a.sh",
    "run_party_a_fixed.py"
)

Push-Location $ProjectRoot
try {
    if (Test-Path -LiteralPath $StageRoot) {
        Remove-Item -LiteralPath $StageRoot -Recurse -Force
    }
    New-Item -ItemType Directory -Force $PackageRoot | Out-Null

    foreach ($Directory in $SourceDirectories) {
        $Source = Join-Path $ProjectRoot $Directory
        if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
            throw "Source directory does not exist: $Source"
        }
        $Destination = Join-Path $PackageRoot $Directory
        & robocopy $Source $Destination /E /NFL /NDL /NJH /NJS /NP `
            /XD "__pycache__" ".pytest_cache" `
            /XF "*.pyc" "*.pyo"
        if ($LASTEXITCODE -ge 8) {
            throw "Failed to copy source directory: $Directory"
        }
    }

    New-Item -ItemType Directory -Force `
        (Join-Path $PackageRoot "tests\multitarget") | Out-Null
    foreach ($TestFile in @(
        "test_party_a_batch.py",
        "test_party_a_fixed_runtime.py"
    )) {
        Copy-Item -Force (Join-Path "tests\multitarget" $TestFile) `
            (Join-Path $PackageRoot "tests\multitarget\$TestFile")
    }

    foreach ($File in $TopLevelFiles) {
        Copy-Item -Force $File (Join-Path $PackageRoot $File)
    }

    $Commit = (& git rev-parse HEAD).Trim()
    $Dirty = -not [string]::IsNullOrWhiteSpace(
        ((& git status --porcelain --untracked-files=all) -join "`n")
    )
    $BuildTime = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    @(
        "product=Party A Orbital Estimator Source"
        "version=$Version"
        "git_commit=$Commit"
        "git_dirty=$($Dirty.ToString().ToLowerInvariant())"
        "built_at_utc=$BuildTime"
        "binary_archive=PartyAOrbitalEstimator-Windows-x64-$Version.zip"
    ) | Set-Content -Encoding UTF8 (Join-Path $PackageRoot "SOURCE_VERSION.txt")

    New-Item -ItemType Directory -Force $ReleaseDir | Out-Null
    if (Test-Path -LiteralPath $Archive) {
        Remove-Item -LiteralPath $Archive -Force
    }
    if (Test-Path -LiteralPath $Checksum) {
        Remove-Item -LiteralPath $Checksum -Force
    }
    Compress-Archive -Path $PackageRoot -DestinationPath $Archive `
        -CompressionLevel Optimal
    $Hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Archive).Hash
    "$Hash  $(Split-Path -Leaf $Archive)" |
        Set-Content -Encoding ASCII $Checksum

    Write-Host "Source archive ready: $Archive"
    Write-Host "SHA256: $Hash"
}
finally {
    Pop-Location
}
