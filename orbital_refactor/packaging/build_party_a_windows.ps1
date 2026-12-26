param(
    [string]$PythonExe = "python",
    [switch]$SkipSmoke,
    [switch]$SkipArchive,
    [switch]$AllowMkl
)

$ErrorActionPreference = "Stop"
$Version = "1.0.0-rc1"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$SpecPath = Join-Path $PSScriptRoot "PartyAOrbitalEstimator.spec"
$ApplicationDir = Join-Path $ProjectRoot "dist\PartyAOrbitalEstimator"
$Executable = Join-Path $ApplicationDir "PartyAOrbitalEstimator.exe"

Push-Location $ProjectRoot
try {
    & $PythonExe -m PyInstaller --noconfirm --clean $SpecPath
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }
    if (-not (Test-Path -LiteralPath $Executable -PathType Leaf)) {
        throw "Packaged executable was not created: $Executable"
    }
    $MklLibraries = @(
        Get-ChildItem -LiteralPath $ApplicationDir -Recurse -File |
            Where-Object { $_.Name -match '^mkl.*\.dll$' }
    )
    if (-not $AllowMkl -and $MklLibraries.Count -gt 0) {
        throw @(
            "The package contains $($MklLibraries.Count) MKL libraries."
            "Build it from a clean CPython venv with requirements-party-a-build.txt,"
            "or pass -AllowMkl only when the larger Conda package is intentional."
        ) -join " "
    }

    Copy-Item -Force "packaging\PARTY_A_README_zh.md" `
        (Join-Path $ApplicationDir "README_zh.md")
    New-Item -ItemType Directory -Force `
        (Join-Path $ApplicationDir "java_example") | Out-Null
    Copy-Item -Force "packaging\java\PartyAEstimatorClient.java" `
        (Join-Path $ApplicationDir "java_example\PartyAEstimatorClient.java")

    $Commit = (& git rev-parse HEAD).Trim()
    $Dirty = -not [string]::IsNullOrWhiteSpace(
        ((& git status --porcelain) -join "`n")
    )
    $BuildTime = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    @(
        "product=Party A Orbital Estimator"
        "version=$Version"
        "git_commit=$Commit"
        "git_dirty=$($Dirty.ToString().ToLowerInvariant())"
        "platform=Windows-x64"
        "built_at_utc=$BuildTime"
    ) | Set-Content -Encoding UTF8 (Join-Path $ApplicationDir "VERSION.txt")

    if (-not $SkipSmoke) {
        $SmokeRoot = Join-Path $ProjectRoot "build\party_a_package_smoke"
        $SmokeInput = Join-Path $SmokeRoot "input.json"
        $SmokeOutput = Join-Path $SmokeRoot "output"
        if (Test-Path -LiteralPath $SmokeRoot) {
            Remove-Item -LiteralPath $SmokeRoot -Recurse -Force
        }
        New-Item -ItemType Directory -Force $SmokeRoot | Out-Null

        & $PythonExe -m examples.generate_party_a_truth_input `
            --output $SmokeInput `
            --duration 4 `
            --observation-segments "0:4" `
            --maximum-observers-per-frame 2
        if ($LASTEXITCODE -ne 0) { throw "Smoke input generation failed." }

        & $Executable $SmokeInput `
            --output $SmokeOutput `
            --scene-id "package-smoke" `
            --image-output-stride 2
        if ($LASTEXITCODE -ne 0) { throw "Packaged estimator smoke failed." }

        $SummaryPath = Join-Path $SmokeOutput "summary.json"
        $TelemetryPath = Join-Path $SmokeOutput "display_telemetry.json"
        if (-not (Test-Path -LiteralPath $SummaryPath -PathType Leaf)) {
            throw "Packaged smoke did not create summary.json."
        }
        if (-not (Test-Path -LiteralPath $TelemetryPath -PathType Leaf)) {
            throw "Packaged smoke did not create display_telemetry.json."
        }
        $Summary = Get-Content -Raw -Encoding UTF8 $SummaryPath | ConvertFrom-Json
        if ($Summary.algorithm.status -ne "COMPLETED") {
            throw "Packaged estimator smoke status is not COMPLETED."
        }
        $Telemetry = Get-Content -Raw -Encoding UTF8 $TelemetryPath |
            ConvertFrom-Json
        $ImagePath = $Telemetry.frames.observationGroups.modalities.imagePath |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
            Select-Object -First 1
        if ([string]::IsNullOrWhiteSpace($ImagePath)) {
            throw "Packaged estimator smoke produced no imagePath."
        }
        $ResolvedImage = Join-Path $SmokeOutput $ImagePath
        if (-not (Test-Path -LiteralPath $ResolvedImage -PathType Leaf)) {
            throw "Packaged estimator imagePath does not resolve: $ImagePath"
        }
    }

    if (-not $SkipArchive) {
        $ReleaseDir = Join-Path $ProjectRoot "release"
        $Archive = Join-Path $ReleaseDir `
            "PartyAOrbitalEstimator-Windows-x64-$Version.zip"
        $Checksum = "$Archive.sha256"
        New-Item -ItemType Directory -Force $ReleaseDir | Out-Null
        if (Test-Path -LiteralPath $Archive) {
            Remove-Item -LiteralPath $Archive -Force
        }
        if (Test-Path -LiteralPath $Checksum) {
            Remove-Item -LiteralPath $Checksum -Force
        }
        Compress-Archive -Path (Join-Path $ApplicationDir "*") `
            -DestinationPath $Archive -CompressionLevel Optimal
        $Hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Archive).Hash
        "$Hash  $(Split-Path -Leaf $Archive)" |
            Set-Content -Encoding ASCII $Checksum
        Write-Host "Release archive ready: $Archive"
        Write-Host "SHA256: $Hash"
    }

    Write-Host "Party-A package ready: $ApplicationDir"
}
finally {
    Pop-Location
}
