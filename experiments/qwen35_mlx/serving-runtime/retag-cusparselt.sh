#!/bin/sh
# The PyPI wheel filename names aarch64. pip check rejects its internal sbsa tag.
# Preserve the verified binary and regenerate the wheel RECORD after correcting that tag.
set -eu
version=$1
library_sha=$2
original="/tmp/install/nvidia_cusparselt_cu13-${version}-py3-none-manylinux2014_aarch64.whl"
python -m wheel unpack "$original" -d /tmp/unpacked
package="/tmp/unpacked/nvidia_cusparselt_cu13-${version}"
metadata="$package/nvidia_cusparselt_cu13-${version}.dist-info/WHEEL"
grep -Fxq 'Tag: py3-none-manylinux2014_sbsa' "$metadata"
sed -i 's/^Tag: py3-none-manylinux2014_sbsa$/Tag: py3-none-manylinux2014_aarch64/' "$metadata"
echo "$library_sha  $package/nvidia/cusparselt/lib/libcusparseLt.so.0" | sha256sum -c -
rm "$original"
SOURCE_DATE_EPOCH=946684800 python -m wheel pack "$package" -d /tmp/install

