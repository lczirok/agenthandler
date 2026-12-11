#!/bin/sh
# Build dist/agenthandler_VERSION_all.deb with Textual bundled (distro python3-textual is too old).
# Usage: scripts/build-deb.sh [VERSION]   (default: version from pyproject.toml)
# Build with the oldest supported Python (3.10) so version-gated backports get bundled.
set -eu
cd "$(dirname "$0")/.."
version=${1:-$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')}
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
lib="$root/usr/lib/agenthandler"

python3 -m pip install --quiet --no-compile --target "$lib" .
rm -rf "$lib/bin"
if find "$lib" -name '*.so' | grep -q .; then
    echo "Compiled extension found; the package would no longer be Architecture: all" >&2
    exit 1
fi

mkdir -p "$root/usr/bin" "$root/usr/share/doc/agenthandler" "$root/DEBIAN"
# A path entry instead of PYTHONPATH, so the bundled libraries don't leak into the agent CLIs it starts.
cat > "$root/usr/bin/agenthandler" <<'EOF'
#!/usr/bin/python3
import sys
sys.path.insert(0, "/usr/lib/agenthandler")
from agenthandler.__main__ import main
main()
EOF
chmod 755 "$root/usr/bin/agenthandler"
cp LICENSE "$root/usr/share/doc/agenthandler/copyright"
cp README.md "$root/usr/share/doc/agenthandler/"

cat > "$root/DEBIAN/control" <<EOF
Package: agenthandler
Version: $version
Architecture: all
Maintainer: lczirok <lczirok@users.noreply.github.com>
Depends: python3 (>= 3.10)
Recommends: git
Section: devel
Priority: optional
Homepage: https://github.com/lczirok/agenthandler
Installed-Size: $(du -sk "$root/usr" | cut -f1)
Description: Terminal app for a coordinator agent and its workers
 Talk to a coordinator that delegates to worker agents running through your own
 Claude Code, Codex and OpenCode CLIs, follow their status, and chat with any
 worker directly from one terminal UI.
EOF

mkdir -p dist
dpkg-deb --root-owner-group --build "$root" "dist/agenthandler_${version}_all.deb"
