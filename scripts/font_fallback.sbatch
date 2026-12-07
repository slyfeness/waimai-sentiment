#!/bin/bash
set -euo pipefail
umask 077
F=/file_storage01/home/weiyu/lanyi/projects/waimai_sentiment
source "$F/scripts/direct_http.sh"
f='pool/main/f/fonts-noto-cjk/fonts-noto-cjk_20220127+repack1-1_all.deb'
file="$F/cache/fonts-noto-cjk.deb"
for prefix in https://archive.ubuntu.com/ubuntu https://mirrors.tuna.tsinghua.edu.cn/ubuntu; do
    if direct_probe "$prefix/$f" && curl -q --noproxy '*' --proxy '' -fSL --connect-timeout 12 --max-time 130 "$prefix/$f" -o "$file.part"; then
        mv "$file.part" "$file"
        break
    fi
done
test -s "$file"
test "$(dpkg-deb -f "$file" Package)" = fonts-noto-cjk
dpkg-deb --fsys-tarfile "$file" | tar -xOf - ./usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc > "$F/assets/fonts/NotoSansCJK-Regular.ttc.part"
test -s "$F/assets/fonts/NotoSansCJK-Regular.ttc.part"
mv "$F/assets/fonts/NotoSansCJK-Regular.ttc.part" "$F/assets/fonts/NotoSansCJK-Regular.ttc"
