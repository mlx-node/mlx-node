#!/bin/bash
# Publishes a Legato desktop release (macOS and/or Windows) to GitHub Releases.
#
# Every Legato release stays a GitHub prerelease so GitHub never promotes it to
# the repository's "Latest" release (which Portato's updater and portato.si/download
# read). Rolling channel prereleases (`legato-mac`, `legato-win`) provide stable
# download URLs for Sparkle and portato.si/download/legato{,-win}.
#
# Environment variables:
#   RELEASE_TAG      Required tag name (legato-v<ver>, legato-mac-v<ver>, legato-win-v<ver>)
#   RELEASE_VERSION  Required semver string (<ver>)
#   COMMIT           Required 40-char commit SHA that built the assets
#   REPOSITORY       Optional owner/repo (default: mlx-node/mlx-node)
#   MAC_DIR          Optional folder with Legato-<ver>.dmg and optional appcast.xml
#   WIN_DIR          Optional folder with Legato-<ver>-win-{x64,arm64}-setup.exe
#   CHANGELOG        Optional path to CHANGELOG.md (default: apps/legato/LegatoMacRelease/CHANGELOG.md)
set -euo pipefail

REPOSITORY=${REPOSITORY:-mlx-node/mlx-node}
CHANGELOG=${CHANGELOG:-apps/legato/LegatoMacRelease/CHANGELOG.md}
MAC_CHANNEL=legato-mac
WIN_CHANNEL=legato-win

fail() {
  echo "::error::$*" >&2
  exit 1
}

: "${RELEASE_TAG:?}"
: "${RELEASE_VERSION:?}"
: "${COMMIT:?}"

[[ $RELEASE_VERSION =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] \
  || fail "RELEASE_VERSION '$RELEASE_VERSION' is not valid semver"

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

has_mac=false
has_win=false
assets=()

if [ -n "${MAC_DIR:-}" ]; then
  mac_dmg="$MAC_DIR/Legato-$RELEASE_VERSION.dmg"
  [ -s "$mac_dmg" ] || fail "Missing macOS DMG: $mac_dmg"
  has_mac=true
  assets+=("$mac_dmg")
fi

if [ -n "${WIN_DIR:-}" ]; then
  win_x64="$WIN_DIR/Legato-$RELEASE_VERSION-win-x64-setup.exe"
  win_arm64="$WIN_DIR/Legato-$RELEASE_VERSION-win-arm64-setup.exe"
  [ -s "$win_x64" ] || fail "Missing Windows x64 installer: $win_x64"
  [ -s "$win_arm64" ] || fail "Missing Windows ARM64 installer: $win_arm64"
  has_win=true
  assets+=("$win_x64" "$win_arm64")
fi

if [ ${#assets[@]} -eq 0 ]; then
  fail "Neither MAC_DIR nor WIN_DIR was provided"
fi

# Generate deterministic SHA256SUMS.txt for the versioned release.
sums_file="$WORK/SHA256SUMS.txt"
: > "$sums_file"
for asset in "${assets[@]}"; do
  hash=$(sha256sum "$asset" | awk '{ print $1 }')
  printf '%s  %s\n' "$hash" "$(basename "$asset")" >> "$sums_file"
done
assets+=("$sums_file")

# Extract matching section from CHANGELOG.md when present.
changelog_notes() {
  [ -f "$CHANGELOG" ] || return 0
  awk -v target="$RELEASE_VERSION" '
    $1 == "##" {
      if (in_section) exit
      if ($2 == target) { in_section = 1; next }
    }
    in_section { print }
  ' "$CHANGELOG" | sed -e '/./,$!d'
}

release_title() {
  if [ "$has_mac" = true ] && [ "$has_win" = true ]; then
    echo "Legato $RELEASE_VERSION"
  elif [ "$has_mac" = true ]; then
    echo "Legato for Mac $RELEASE_VERSION"
  else
    echo "Legato for Windows $RELEASE_VERSION"
  fi
}

# Compare two semver strings: returns 0 if $1 >= $2 (stable > prerelease of same core).
version_ge() {
  python3 - "$1" "$2" <<'PY'
import re, sys

def key(v: str):
    m = re.fullmatch(r'(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?', v)
    if not m:
        raise SystemExit(2)
    core = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    pre = m.group(4)
    if pre is None:
        return (core, 1, ())
    parts = []
    for p in pre.split('.'):
        parts.append((0, int(p)) if p.isdigit() else (1, p))
    return (core, 0, tuple(parts))

sys.exit(0 if key(sys.argv[1]) >= key(sys.argv[2]) else 1)
PY
}

# Newest existing published (non-draft) stable X.Y.Z release across a list of tag prefixes.
newest_version_for() {
  local releases
  releases=$(gh api --paginate "repos/$REPOSITORY/releases?per_page=100" \
    --jq '.[] | select(.draft == false) | .tag_name') \
    || fail "Failed to list published releases for $REPOSITORY"
  python3 - "$releases" "$@" <<'PY'
import re, sys

tags = sys.argv[1].splitlines()
prefixes = sys.argv[2:]

def key(v: str):
    m = re.fullmatch(r'(\d+)\.(\d+)\.(\d+)', v)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))

best = None
best_k = None
for tag in tags:
    tag = tag.strip()
    for p in prefixes:
        if tag.startswith(p):
            v = tag[len(p):]
            k = key(v)
            if k is not None and (best_k is None or k > best_k):
                best, best_k = v, k
if best:
    print(best)
PY
}

# Zero-downtime asset swap on a rolling channel release: upload as next-<name>,
# delete old <name>, then PATCH next-<name> -> <name> with retries so a transient
# API hiccup after deletion does not leave the public URL missing.
replace_channel_asset() {
  local channel=$1 src=$2 name=$3
  local staged="$WORK/next-$name"
  cp "$src" "$staged"
  gh release upload "$channel" "$staged" --clobber --repo "$REPOSITORY"
  local files old new attempt
  files=$(gh api "repos/$REPOSITORY/releases/tags/$channel" --jq '.assets[] | "\(.name) \(.id)"')
  old=$(awk -v n="$name" '$1 == n { print $2 }' <<< "$files")
  new=$(awk -v n="next-$name" '$1 == n { print $2 }' <<< "$files")
  [ -n "$new" ] || fail "Upload succeeded but next-$name was not found on $channel"
  [ -z "$old" ] || gh api --method DELETE "repos/$REPOSITORY/releases/assets/$old"
  for attempt in 1 2 3 4 5; do
    if gh api --method PATCH "repos/$REPOSITORY/releases/assets/$new" -f name="$name" --silent; then
      return 0
    fi
    sleep $((attempt * 2))
  done
  fail "Failed to rename next-$name to $name on $channel after 5 attempts"
}

# 1. Create or verify the versioned prerelease for $RELEASE_TAG.
state=$(gh release view "$RELEASE_TAG" --repo "$REPOSITORY" --json isDraft --jq .isDraft 2>/dev/null) || state=none
if [ "$state" = true ]; then
  echo "Deleting leftover draft release $RELEASE_TAG..."
  gh release delete "$RELEASE_TAG" --yes --repo "$REPOSITORY"
  state=none
fi

if [ "$state" = none ]; then
  notes_text=$(changelog_notes)
  title=$(release_title)
  if [ -n "$notes_text" ]; then
    printf '%s\n' "$notes_text" > "$WORK/notes.md"
    gh release create "$RELEASE_TAG" --draft --prerelease --verify-tag --repo "$REPOSITORY" \
      --title "$title" --notes-file "$WORK/notes.md"
  else
    gh release create "$RELEASE_TAG" --draft --prerelease --verify-tag --repo "$REPOSITORY" \
      --title "$title" --generate-notes
  fi

  gh release upload "$RELEASE_TAG" "${assets[@]}" --clobber --repo "$REPOSITORY"

  # Verify every asset is uploaded with exact byte size before publishing draft.
  rel_id=$(gh release view "$RELEASE_TAG" --repo "$REPOSITORY" --json databaseId --jq .databaseId)
  rel_json=$(gh api "repos/$REPOSITORY/releases/$rel_id")
  for asset in "${assets[@]}"; do
    aname=$(basename "$asset")
    expected_size=$(stat -c%s "$asset")
    actual=$(jq -r --arg n "$aname" '.assets[] | select(.name == $n) | "\(.state) \(.size)"' <<< "$rel_json")
    if [ "$actual" != "uploaded $expected_size" ]; then
      fail "Draft release asset verification failed for $aname: expected 'uploaded $expected_size', got '$actual'"
    fi
  done

  gh release edit "$RELEASE_TAG" --draft=false --prerelease --verify-tag --repo "$REPOSITORY"
  echo "Published prerelease $RELEASE_TAG."
else
  echo "Release $RELEASE_TAG already exists; verifying hosted assets match local build..."
  for asset in "${assets[@]}"; do
    aname=$(basename "$asset")
    curl -fsSL --retry 5 --retry-all-errors -o "$WORK/remote-$aname" \
      "https://github.com/$REPOSITORY/releases/download/$RELEASE_TAG/$aname"
    cmp "$WORK/remote-$aname" "$asset" \
      || fail "Release $RELEASE_TAG already exists with different bytes for $aname"
  done
fi

# Rolling channels (`legato-mac`, `legato-win`) track stable X.Y.Z releases only,
# so prerelease tags (e.g. `0.2.0-beta.1`) stay isolated on their versioned release.
is_prerelease_semver=false
if [[ "$RELEASE_VERSION" == *-* ]]; then
  is_prerelease_semver=true
  echo "::notice::Version $RELEASE_VERSION is a prerelease; skipping rolling channel updates ($MAC_CHANNEL / $WIN_CHANNEL)."
fi

# 2. Update rolling Mac channel (`legato-mac`) when Mac was built (stable only).
if [ "$has_mac" = true ] && [ "$is_prerelease_semver" = false ]; then
  newest_mac=$(newest_version_for "legato-v" "legato-mac-v")
  if [ -n "$newest_mac" ] && ! version_ge "$RELEASE_VERSION" "$newest_mac"; then
    echo "::notice::Skipping rolling $MAC_CHANNEL update because $newest_mac is newer than $RELEASE_VERSION."
  else
    # Verify exact hosted bytes match before updating Sparkle feed / rolling DMG.
    curl -fsSL --retry 5 --retry-all-errors -o "$WORK/public-mac.dmg" \
      "https://github.com/$REPOSITORY/releases/download/$RELEASE_TAG/$(basename "$mac_dmg")"
    cmp "$WORK/public-mac.dmg" "$mac_dmg" \
      || fail "Hosted $(basename "$mac_dmg") does not match local build"

    appcast="$MAC_DIR/appcast.xml"
    channel_exists=false
    channel_has_appcast=false
    if gh release view "$MAC_CHANNEL" --repo "$REPOSITORY" >/dev/null 2>&1; then
      channel_exists=true
      if gh api "repos/$REPOSITORY/releases/tags/$MAC_CHANNEL" --jq '.assets[].name' | grep -qx 'appcast.xml'; then
        channel_has_appcast=true
      fi
    fi

    if [ ! -s "$appcast" ]; then
      if [ "$channel_has_appcast" = true ]; then
        fail "Refusing to update $MAC_CHANNEL without appcast.xml because Sparkle updates were already active; configure LEGATO_UPDATE_KEY"
      fi
      echo "::warning::LEGATO_UPDATE_KEY is not set; publishing Legato.dmg to $MAC_CHANNEL without appcast.xml (Sparkle auto-updates inactive)."
    fi

    if [ "$channel_exists" = false ]; then
      gh release create "$MAC_CHANNEL" --prerelease --target "$COMMIT" --repo "$REPOSITORY" \
        --title "Legato for Mac, newest version" \
        --notes "Legato.dmg is always the newest version of Legato for Mac. Installed apps find their updates in appcast.xml."
    fi

    replace_channel_asset "$MAC_CHANNEL" "$mac_dmg" "Legato.dmg"
    if [ -s "$appcast" ]; then
      replace_channel_asset "$MAC_CHANNEL" "$appcast" "appcast.xml"
    fi
    echo "Updated rolling channel $MAC_CHANNEL -> $RELEASE_VERSION."
  fi
fi

# 3. Update rolling Windows channel (`legato-win`) when Windows was built (stable only).
if [ "$has_win" = true ] && [ "$is_prerelease_semver" = false ]; then
  newest_win=$(newest_version_for "legato-v" "legato-win-v")
  if [ -n "$newest_win" ] && ! version_ge "$RELEASE_VERSION" "$newest_win"; then
    echo "::notice::Skipping rolling $WIN_CHANNEL update because $newest_win is newer than $RELEASE_VERSION."
  else
    if ! gh release view "$WIN_CHANNEL" --repo "$REPOSITORY" >/dev/null 2>&1; then
      gh release create "$WIN_CHANNEL" --prerelease --target "$COMMIT" --repo "$REPOSITORY" \
        --title "Legato for Windows, newest version" \
        --notes "Legato-win-x64-setup.exe and Legato-win-arm64-setup.exe are always the newest versions of Legato for Windows."
    fi

    win_sums="$WORK/win-channel-SHA256SUMS.txt"
    {
      printf '%s  %s\n' "$(sha256sum "$win_x64" | awk '{ print $1 }')" "Legato-win-x64-setup.exe"
      printf '%s  %s\n' "$(sha256sum "$win_arm64" | awk '{ print $1 }')" "Legato-win-arm64-setup.exe"
    } > "$win_sums"

    replace_channel_asset "$WIN_CHANNEL" "$win_x64" "Legato-win-x64-setup.exe"
    replace_channel_asset "$WIN_CHANNEL" "$win_arm64" "Legato-win-arm64-setup.exe"
    replace_channel_asset "$WIN_CHANNEL" "$win_sums" "SHA256SUMS.txt"
    echo "Updated rolling channel $WIN_CHANNEL -> $RELEASE_VERSION."
  fi
fi

echo "Legato $RELEASE_VERSION is out: https://github.com/$REPOSITORY/releases/tag/$RELEASE_TAG"
