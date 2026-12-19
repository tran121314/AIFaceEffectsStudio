#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCHEME="AIFaceEffectsStudio"
PROJECT_PATH="${PROJECT_DIR}/AIFaceEffectsStudio.xcodeproj"
BUILD_DIR="${PROJECT_DIR}/build"
ARCHIVE_PATH="${BUILD_DIR}/${SCHEME}.xcarchive"
EXPORT_DIR="${BUILD_DIR}/ipa"
EXPORT_OPTIONS_PLIST="${BUILD_DIR}/ExportOptions.plist"

echo "=== AI Face Effects Studio — iOS Build & IPA Pipeline ==="

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[ERROR] macOS with Xcode is required to build iOS targets and export an IPA."
  exit 1
fi

if ! command -v xcodebuild >/dev/null 2>&1; then
  echo "[ERROR] xcodebuild not found. Install Xcode and run xcode-select."
  exit 1
fi

if [[ ! -d "${PROJECT_PATH}" ]]; then
  if command -v xcodegen >/dev/null 2>&1; then
    echo "[INFO] Generating Xcode project via XcodeGen..."
    (cd "${PROJECT_DIR}" && xcodegen generate)
  else
    echo "[ERROR] ${PROJECT_PATH} not found and xcodegen is not installed."
    exit 1
  fi
fi

mkdir -p "${BUILD_DIR}" "${EXPORT_DIR}"

# Check for valid Apple signing identities
IDENTITIES="$(security find-identity -v -p codesigning 2>/dev/null || true)"
HAS_SIGNING=0
if echo "${IDENTITIES}" | grep -qE "Apple Distribution|Apple Development|iPhone Distribution"; then
  HAS_SIGNING=1
fi

TEAM_ID="${APPLE_TEAM_ID:-}"
EXPORT_METHOD="${IPA_EXPORT_METHOD:-development}"

if [[ "${HAS_SIGNING}" -eq 0 || -z "${TEAM_ID}" ]]; then
  echo "[WARN] Missing Apple signing certificate or APPLE_TEAM_ID."
  echo "[INFO] Building unsigned generic iOS archive for verification only (NO IPA will be fabricated)."
  xcodebuild \
    -project "${PROJECT_PATH}" \
    -scheme "${SCHEME}" \
    -configuration Release \
    -destination "generic/platform=iOS" \
    -archivePath "${ARCHIVE_PATH}" \
    CODE_SIGNING_ALLOWED=NO \
    CODE_SIGNING_REQUIRED=NO \
    clean archive
  echo "[INFO] Unsigned archive created at: ${ARCHIVE_PATH}"
  echo "[ACTION REQUIRED] To export a real installable IPA:"
  echo "  1. Install a valid Apple Development/Distribution certificate in Keychain."
  echo "  2. Install the matching Provisioning Profile for com.aifaceeffects.studio."
  echo "  3. Run: APPLE_TEAM_ID=<YOUR_TEAM_ID> IPA_EXPORT_METHOD=development ./scripts/build_ipa.sh"
  exit 0
fi

echo "[INFO] Signing identity detected. Archiving with Team ID: ${TEAM_ID}"
xcodebuild \
  -project "${PROJECT_PATH}" \
  -scheme "${SCHEME}" \
  -configuration Release \
  -destination "generic/platform=iOS" \
  -archivePath "${ARCHIVE_PATH}" \
  DEVELOPMENT_TEAM="${TEAM_ID}" \
  clean archive

cat > "${EXPORT_OPTIONS_PLIST}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>method</key>
  <string>${EXPORT_METHOD}</string>
  <key>teamID</key>
  <string>${TEAM_ID}</string>
  <key>signingStyle</key>
  <string>automatic</string>
  <key>compileBitcode</key>
  <false/>
</dict>
</plist>
EOF

xcodebuild \
  -exportArchive \
  -archivePath "${ARCHIVE_PATH}" \
  -exportPath "${EXPORT_DIR}" \
  -exportOptionsPlist "${EXPORT_OPTIONS_PLIST}"

IPA_FILE="$(find "${EXPORT_DIR}" -maxdepth 1 -name "*.ipa" | head -n 1 || true)"
if [[ -z "${IPA_FILE}" || ! -s "${IPA_FILE}" ]]; then
  echo "[ERROR] Export finished but no non-empty IPA file was produced."
  exit 1
fi

echo "[SUCCESS] Verified signed IPA exported at: ${IPA_FILE}"
echo "[NOTE] Distribution method: ${EXPORT_METHOD} (installable only on devices/channels authorized by this profile)."
