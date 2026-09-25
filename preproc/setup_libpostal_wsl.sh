#!/usr/bin/env bash
set -uo pipefail
LOG() { echo "[$(date -u +%H:%M:%S)] $*"; }

export DEBIAN_FRONTEND=noninteractive

LOG "=== step 1: disable phantom WSL proxy for apt ==="
mkdir -p /etc/apt/apt.conf.d
cat > /etc/apt/apt.conf.d/99-noproxy <<'EOF'
Acquire::http::Proxy "DIRECT";
Acquire::https::Proxy "DIRECT";
EOF
export http_proxy=""
export https_proxy=""
export HTTP_PROXY=""
export HTTPS_PROXY=""
export no_proxy="*"

LOG "=== step 2: apt-get update/install build deps ==="
apt-get update -o Acquire::http::Proxy=DIRECT -o Acquire::https::Proxy=DIRECT 2>&1 | tail -20
apt-get install -y -o Acquire::http::Proxy=DIRECT -o Acquire::https::Proxy=DIRECT \
    autoconf automake libtool pkg-config build-essential git curl \
    python3-pip python3-dev python3-venv 2>&1 | tail -60

LOG "=== step 3: fetch libpostal source ==="
mkdir -p /opt/build
cd /opt/build
rm -rf libpostal
curl -fSL --noproxy '*' -o libpostal.tar.gz https://github.com/openvenues/libpostal/archive/refs/heads/master.tar.gz
mkdir -p libpostal
tar -xzf libpostal.tar.gz -C libpostal --strip-components=1
cd libpostal

LOG "=== step 4: bootstrap/configure/build libpostal ==="
./bootstrap.sh
mkdir -p /opt/libpostal_data
./configure --datadir=/opt/libpostal_data
make -j"$(nproc)"

LOG "=== step 5: install libpostal ==="
make install
ldconfig

LOG "=== step 6: download libpostal model data (large, several GB) ==="
/usr/local/bin/libpostal_data download all /opt/libpostal_data

LOG "=== step 7: install python bindings (pypostal) ==="
export PKG_CONFIG_PATH=/usr/local/lib/pkgconfig:${PKG_CONFIG_PATH:-}
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}
pip3 install --no-cache-dir --proxy "" postal 2>&1 | tail -40
if ! python3 -c "from postal.parser import parse_address" 2>/dev/null; then
    LOG "pip package 'postal' didn't work, trying pypostal from source"
    cd /opt/build
    rm -rf pypostal
    git -c http.proxy= -c https.proxy= clone --depth 1 https://github.com/openvenues/pypostal.git
    cd pypostal
    pip3 install --no-cache-dir .
fi

LOG "=== step 8: verify ==="
python3 -c "
from postal.parser import parse_address
from postal.expand import expand_address
print('PARSE:', parse_address('1795 Westchester Drive, High Point, NC'))
print('EXPAND:', expand_address('1795 Westchester Dr, High Point, NC')[:5])
"
LOG "=== DONE ==="
