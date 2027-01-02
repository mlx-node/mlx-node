#!/bin/bash
# Makes a release of Legato for Mac ("Release" in docs/legato-mac.md).
#
#   release.sh version                 the number of the first version in CHANGELOG.md
#   release.sh notes                   what is new in it
#   release.sh package <app> <folder>  signs a Legato.app that was built without a signature, and writes
#                                      Legato-<version>.dmg and appcast.xml into the folder
#   release.sh publish <folder>        puts what `package` wrote on GitHub, and offers it to installed apps. It can run
#                                      again after a failure
#   release.sh new-key                 makes the update key: into the login keychain, and to GitHub. Once, by the owner
#
# What `package` reads from the environment:
#
#   SIGN_IDENTITY   the certificate. "-" is a test without one
#   UPDATE_KEY      the private update key. Without it the app never updates itself, and there is no appcast.xml
#   NOTARY_KEY, NOTARY_KEY_ID, NOTARY_ISSUER
#                   the file, the id and the issuer of an App Store Connect key. Without them Apple gets nothing, and
#                   other Macs refuse the app
#
# `publish` needs COMMIT, the commit that the app was built from.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPOSITORY=mlx-node/mlx-node
# The release with the feed. Its address is in each app that is out (SUFeedURL).
CHANNEL=legato-mac

fail() {
  echo "::error::$*" >&2
  exit 1
}

version() {
  local version
  if [ -n "${RELEASE_VERSION:-}" ]; then
    version=$RELEASE_VERSION
  else
    version=$(awk '$1 == "##" { print $2; exit }' "$HERE/CHANGELOG.md")
  fi
  [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] \
    || fail "version '$version' is not valid semver (expected e.g. 1.2.3 or 1.2.3-beta.1)"
  echo "$version"
}

# Strictly ordered numeric CFBundleVersion so prereleases always sort below their
# corresponding stable release in Sparkle while satisfying Apple's numeric rule:
#   major * 100_000_000 + minor * 100_000 + patch * 100 + stage
# where stage is 1..89 for prereleases (alpha < beta < rc) and 99 for stable.
bundle_version() {
  local ver=$1 core pre major minor patch stage num
  core=${ver%%-*}
  IFS=. read -r major minor patch <<< "$core"
  (( 10#$minor < 1000 && 10#$patch < 1000 )) \
    || fail "version '$ver' minor/patch must be < 1000 for numeric CFBundleVersion"
  if [[ "$ver" != *-* ]]; then
    stage=99
  else
    pre=${ver#*-}
    num=0
    if [[ "$pre" =~ ([0-9]+)$ ]]; then
      num=$((10#${BASH_REMATCH[1]}))
    fi
    case "$pre" in
      alpha | alpha.*)
        (( num < 29 )) || num=28
        stage=$((1 + num))
        ;;
      beta | beta.*)
        (( num < 29 )) || num=28
        stage=$((30 + num))
        ;;
      rc | rc.*)
        (( num < 29 )) || num=28
        stage=$((60 + num))
        ;;
      *)
        stage=1
        ;;
    esac
  fi
  echo $(( 10#$major * 100000000 + 10#$minor * 100000 + 10#$patch * 100 + stage ))
}

notes() {
  local target content
  target=$(version)
  content=$(awk -v target="$target" '
    $1 == "##" {
      if (in_section) exit
      if ($2 == target) { in_section = 1; next }
    }
    in_section { print }
  ' "$HERE/CHANGELOG.md" | sed -e '/./,$!d')
  if [ -n "$content" ]; then
    printf '%s\n' "$content"
  else
    printf 'Legato %s\n' "$target"
  fi
}

sign() { # <options and code>
  if [ "$SIGN_IDENTITY" = - ]; then
    # Without a team the hardened runtime refuses the app's own framework.
    codesign --force --sign - --timestamp=none "$@"
  else
    codesign --force --sign "$SIGN_IDENTITY" --timestamp --options runtime "$@"
  fi
}

# `codesign --verify --deep` accepts a program inside that Apple refuses after minutes, so look at each one here.
check() { # <app>
  codesign --verify --deep --strict "$1"
  [ "$SIGN_IDENTITY" != - ] || return 0
  local file about rights team count=0
  team=$(codesign -dvv "$1" 2>&1 | sed -n 's/^TeamIdentifier=//p')
  [ -n "$team" ] && [ "$team" != "not set" ] || fail "the app has no team"
  while IFS= read -r -d '' file; do
    file -b "$file" | grep -q Mach-O || continue
    about=$(codesign -dvv "$file" 2>&1) || fail "$file has no signature"
    grep -qx "TeamIdentifier=$team" <<< "$about" || fail "$file is not signed by $team"
    grep -q '^CodeDirectory .*flags=.*runtime' <<< "$about" || fail "$file has no hardened runtime"
    grep -q '^Timestamp=' <<< "$about" || fail "$file has no timestamp"
    rights=$(codesign -d --entitlements - --xml "$file" 2> /dev/null)
    [[ $rights != *get-task-allow* ]] || fail "$file lets a debugger in"
    count=$((count + 1))
  done < <(find "$1" -type f -print0)
  echo "$count programs are signed by $team"
}

notarize() { # <app or disk image>
  local sent=$1 answer
  if [ -d "$1" ]; then
    sent=$WORK/notarize.zip
    ditto -c -k --keepParent "$1" "$sent"
  fi
  local key=(--key "$NOTARY_KEY" --key-id "$NOTARY_KEY_ID" --issuer "$NOTARY_ISSUER")
  # An answer of "Invalid" is not an error of notarytool, and only the log has the reason.
  answer=$(xcrun notarytool submit "$sent" "${key[@]}" --wait --timeout 45m --output-format json)
  if [ "$(plutil -extract status raw -o - - <<< "$answer")" != Accepted ]; then
    xcrun notarytool log "$(plutil -extract id raw -o - - <<< "$answer")" "${key[@]}" >&2 || true
    fail "Apple did not accept ${1##*/}: $answer"
  fi
  xcrun stapler staple "$1"
  xcrun stapler validate "$1"
}

package() { # <app> <folder>
  local out version bundle_version tag info app image framework public
  : "${SIGN_IDENTITY:?}"
  mkdir -p "$2"
  out=$(cd "$2" && pwd)
  version=$(version)
  bundle_version=$(bundle_version "$version")
  tag=${RELEASE_TAG:-legato-v$version}
  image=$out/Legato-$version.dmg
  WORK=$(mktemp -d)
  trap 'rm -rf "$WORK"' EXIT

  mkdir "$WORK/image"
  app=$WORK/image/Legato.app
  info=$app/Contents/Info.plist
  ditto "$1" "$app"

  # CFBundleVersion must be numeric dot-separated for Apple notarization/Info.plist.
  plutil -replace CFBundleShortVersionString -string "$version" "$info"
  plutil -replace CFBundleVersion -string "$bundle_version" "$info"
  if [ -n "${UPDATE_KEY:-}" ]; then
    public=$(xcrun swift "$HERE/appcast.swift" public-key)
    plutil -replace SUPublicEDKey -string "$public" "$info"
  fi

  # Sparkle needs these services only in a sandbox.
  framework=$app/Contents/Frameworks/Sparkle.framework
  rm -rf "$framework/XPCServices" "$framework/Versions/B/XPCServices"
  sign "$framework/Versions/B/Autoupdate"
  sign "$framework/Versions/B/Updater.app"
  sign "$framework"
  sign --entitlements "$HERE/../LegatoMac/LegatoMac.entitlements" "$app"
  check "$app"
  # The app has a ticket of its own, so its first start needs no network.
  [ -z "${NOTARY_KEY:-}" ] || notarize "$app"

  ln -s /Applications "$WORK/image/Applications"
  hdiutil create -quiet -volname Legato -srcfolder "$WORK/image" -ov -format UDZO "$image"
  if [ "$SIGN_IDENTITY" != - ]; then
    codesign --force --sign "$SIGN_IDENTITY" --timestamp "$image"
  fi
  if [ -n "${NOTARY_KEY:-}" ]; then
    notarize "$image"
    # What Gatekeeper says to a person who opens them.
    spctl --assess --verbose=2 --type execute "$app"
    spctl --assess --verbose=2 --type open --context context:primary-signature "$image"
  fi

  # The last step: a ticket changes the disk image, and the feed has the signature of its bytes.
  # Only stable X.Y.Z builds emit appcast.xml so prerelease tags never collide on CFBundleVersion
  # or auto-push betas onto the public Sparkle feed.
  if [ -n "${UPDATE_KEY:-}" ] && [[ "$version" != *-* ]]; then
    notes | xcrun swift "$HERE/appcast.swift" feed "$image" "$info" \
      "https://github.com/$REPOSITORY/releases/download/$tag/${image##*/}" > "$out/appcast.xml"
  fi
  echo "Legato $version: $image"
}

# The newest version that is out. Only a published release has a tag.
newest() {
  gh api --paginate "repos/$REPOSITORY/git/matching-refs/tags/legato-v" \
    --jq '.[].ref | ltrimstr("refs/tags/legato-v")' | sort -V | tail -1
}

# `gh release upload --clobber` deletes the old file before it sends the new one, and after a failure there installed
# apps find no feed.
replace() { # <file> <its name in the release>
  local files old new
  cp "$1" "$WORK/next-$2"
  gh release upload "$CHANNEL" "$WORK/next-$2" --clobber --repo "$REPOSITORY"
  files=$(gh api "repos/$REPOSITORY/releases/tags/$CHANNEL" --jq '.assets[] | "\(.name) \(.id)"')
  old=$(awk -v name="$2" '$1 == name { print $2 }' <<< "$files")
  new=$(awk -v name="next-$2" '$1 == name { print $2 }' <<< "$files")
  [ -z "$old" ] || gh api --method DELETE "repos/$REPOSITORY/releases/assets/$old"
  gh api --method PATCH "repos/$REPOSITORY/releases/assets/$new" -f name="$2" --silent
}

publish() { # <folder>
  local version tag image newest state
  : "${COMMIT:?}"
  version=$(version)
  tag=legato-v$version
  image=$1/Legato-$version.dmg
  [ -s "$image" ] || fail "there is no ${image##*/}"
  [ -s "$1/appcast.xml" ] || fail "there is no appcast.xml, because the app was packaged without the update key"
  WORK=$(mktemp -d)
  trap 'rm -rf "$WORK"' EXIT

  # An older build must not take the newest version away.
  newest=$(newest)
  if [ "$(printf '%s\n' "$newest" "$version" | sort -V | tail -1)" != "$version" ]; then
    fail "Version $newest is out, and it is newer than $version"
  fi

  # A draft is from a run that stopped in the middle of the upload.
  state=$(gh release view "$tag" --repo "$REPOSITORY" --json isDraft --jq .isDraft 2> /dev/null) || state=none
  [ "$state" != true ] || gh release delete "$tag" --yes --repo "$REPOSITORY"
  if [ "$state" != false ]; then
    notes > "$WORK/notes.md"
    # A prerelease can never become the "latest" release, which installed Portato apps read for their own updates.
    gh release create "$tag" "$image" --prerelease --target "$COMMIT" --repo "$REPOSITORY" \
      --title "Legato for Mac $version" --notes-file "$WORK/notes.md"
  fi
  # The feed has the signature of these bytes.
  curl -fsSL --retry 5 --retry-all-errors -o "$WORK/public.dmg" \
    "https://github.com/$REPOSITORY/releases/download/$tag/${image##*/}"
  cmp "$WORK/public.dmg" "$image" || fail "Version $version is out already, with another disk image. CHANGELOG.md needs a newer version"

  if ! gh release view "$CHANNEL" --repo "$REPOSITORY" > /dev/null 2>&1; then
    gh release create "$CHANNEL" --prerelease --target "$COMMIT" --repo "$REPOSITORY" \
      --title "Legato for Mac, newest version" \
      --notes "Legato.dmg is always the newest version of Legato for Mac. Installed apps find their updates in appcast.xml."
  fi
  replace "$image" Legato.dmg
  # The last step: with the feed, installed apps get the version.
  replace "$1/appcast.xml" appcast.xml
  echo "Legato for Mac $version is out: https://github.com/$REPOSITORY/releases/tag/$tag"
}

new_key() {
  local item="Legato update key" key
  if security find-generic-password -s "$item" > /dev/null 2>&1; then
    fail "the login keychain has a '$item' already"
  fi
  key=$(openssl rand -base64 32)
  # From stdin, so that no other process sees the key.
  printf 'add-generic-password -a legato -s "%s" -w "%s"\n' "$item" "$key" | security -i
  [ "$(security find-generic-password -s "$item" -w)" = "$key" ] || fail "the keychain did not keep the key"
  printf '%s' "$key" | gh secret set LEGATO_UPDATE_KEY --repo "$REPOSITORY" --env desktop-release
}

case "${1:-}" in
  version | notes) "$1" ;;
  package) [ $# = 3 ] || fail "package needs an app and a folder"; package "$2" "$3" ;;
  publish) [ $# = 2 ] || fail "publish needs a folder"; publish "$2" ;;
  new-key) new_key ;;
  *) fail "it knows version, notes, package, publish and new-key" ;;
esac
