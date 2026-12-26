#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_executable="${PYTHON_EXE:-python}"
version="1.0.0-rc1"
application_name="PartyAOrbitalEstimator"
application_dir="$project_root/dist/$application_name"
executable="$application_dir/$application_name"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This package must be built on Linux." >&2
  exit 2
fi
case "$(uname -m)" in
  x86_64|amd64) ;;
  *)
    echo "Unsupported architecture: $(uname -m); expected x86_64." >&2
    exit 2
    ;;
esac

cd "$project_root"
"$python_executable" -m PyInstaller --noconfirm --clean \
  packaging/PartyAOrbitalEstimator.spec

if [[ ! -x "$executable" ]]; then
  echo "Packaged executable was not created: $executable" >&2
  exit 1
fi

cp packaging/PARTY_A_README_zh.md "$application_dir/README_zh.md"
mkdir -p "$application_dir/java_example"
cp packaging/java/PartyAEstimatorClient.java \
  "$application_dir/java_example/PartyAEstimatorClient.java"

git_root="$(git -C "$project_root" rev-parse --show-toplevel 2>/dev/null || true)"
if [[ "$git_root" == "$project_root" ]]; then
  commit="$(git -C "$project_root" rev-parse HEAD)"
  if [[ -n "$(git -C "$project_root" status --porcelain --untracked-files=all)" ]]; then
    dirty=true
  else
    dirty=false
  fi
elif [[ -f "$project_root/SOURCE_VERSION.txt" ]]; then
  commit="$(awk -F= '$1 == "git_commit" {sub(/\r$/, "", $2); print $2; exit}' \
    "$project_root/SOURCE_VERSION.txt")"
  dirty="$(awk -F= '$1 == "git_dirty" {sub(/\r$/, "", $2); print $2; exit}' \
    "$project_root/SOURCE_VERSION.txt")"
  commit="${commit:-unknown}"
  dirty="${dirty:-unknown}"
else
  commit=unknown
  dirty=unknown
fi
build_time="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat > "$application_dir/VERSION.txt" <<EOF
product=Party A Orbital Estimator
version=$version
git_commit=$commit
git_dirty=$dirty
platform=Ubuntu-x86_64
built_at_utc=$build_time
EOF

if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  smoke_root="$project_root/build/party_a_linux_package_smoke"
  smoke_input="$smoke_root/input.json"
  smoke_output="$smoke_root/output"
  rm -rf -- "$smoke_root"
  mkdir -p "$smoke_root"

  "$python_executable" -m examples.generate_party_a_truth_input \
    --output "$smoke_input" \
    --duration 4 \
    --observation-segments "0:4" \
    --maximum-observers-per-frame 2

  "$executable" "$smoke_input" \
    --output "$smoke_output" \
    --scene-id "package-smoke-linux" \
    --image-output-stride 2

  "$python_executable" - \
    "$smoke_output/summary.json" \
    "$smoke_output/display_telemetry.json" \
    "$smoke_output" <<'PY'
import json
from pathlib import Path
import sys

summary_path = Path(sys.argv[1])
telemetry_path = Path(sys.argv[2])
output_directory = Path(sys.argv[3])

summary = json.loads(summary_path.read_text(encoding="utf-8"))
if summary["algorithm"]["status"] != "COMPLETED":
    raise SystemExit("Packaged estimator smoke status is not COMPLETED.")

payload = json.loads(telemetry_path.read_text(encoding="utf-8"))
image_paths = []
for frame in payload.get("frames", []):
    for group in frame.get("observationGroups", []):
        for modality in group.get("modalities", []):
            image_path = modality.get("imagePath")
            if image_path:
                image_paths.append(image_path)
if not image_paths:
    raise SystemExit("Packaged estimator smoke produced no imagePath.")
if not (output_directory / image_paths[0]).is_file():
    raise SystemExit(f"imagePath does not resolve: {image_paths[0]}")
PY
fi

if [[ "${SKIP_ARCHIVE:-0}" != "1" ]]; then
  release_dir="$project_root/release"
  archive="$release_dir/PartyAOrbitalEstimator-Ubuntu-x86_64-$version.tar.gz"
  checksum="$archive.sha256"
  mkdir -p "$release_dir"
  rm -f -- "$archive" "$checksum"
  tar -czf "$archive" -C "$project_root/dist" "$application_name"
  sha256sum "$archive" > "$checksum"
  echo "Release archive ready: $archive"
  echo "SHA256: $(cut -d' ' -f1 "$checksum")"
fi

echo "Party-A Ubuntu package ready: $application_dir"
