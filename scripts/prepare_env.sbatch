#!/bin/bash
set -euo pipefail
umask 077
F=/file_storage01/home/weiyu/lanyi/projects/waimai_sentiment
E=/file_storage01/home/weiyu/lanyi/envs/waimai
B=/file_storage01/home/weiyu/lanyi/envs/successful_phase05_20261007
source "$F/scripts/direct_http.sh"
export PIP_CACHE_DIR="$F/cache/pip" TMPDIR="$F/cache/tmp"
mkdir -p "$TMPDIR"
"$B/bin/python" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12),sys.version'
if [[ ! -x "$E/bin/python" ]]; then "$B/bin/python" -m venv "$E"; fi
site=$("$E/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
parent=$("$B/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$parent" > "$site/waimai_shared_cuda.pth"
mapfile -t missing < <("$E/bin/python" - "$F/requirements.txt" <<'PY'
import sys
from importlib.metadata import version, PackageNotFoundError
from pip._vendor.packaging.requirements import Requirement
for text in open(sys.argv[1], encoding="utf-8"):
    r = Requirement(text)
    try:
        if version(r.name) in r.specifier:
            continue
    except PackageNotFoundError:
        pass
    print(str(r))
PY
)
printf 'Missing dependencies: %s\n' "${missing[*]:-none}"
if (( ${#missing[@]} )); then
    installed=0
    if direct_probe 'https://pypi.org/simple/' && direct_probe 'https://files.pythonhosted.org/'; then
        if "$E/bin/python" -m pip install --disable-pip-version-check --timeout 14 --retries 1 --index-url 'https://pypi.org/simple' "${missing[@]}"; then installed=1; fi
    fi
    if (( ! installed )); then
        direct_probe 'https://pypi.tuna.tsinghua.edu.cn/simple/'
        "$E/bin/python" -m pip install --disable-pip-version-check --timeout 14 --retries 1 --index-url 'https://pypi.tuna.tsinghua.edu.cn/simple' "${missing[@]}"
    fi
fi
"$E/bin/python" -m pip freeze > "$F/results/logs/pip_freeze.txt"
"$E/bin/python" - <<'PY'
import accelerate, cleanlab, datasets, jieba, matplotlib, numpy, pandas, scipy, sklearn, torch, tqdm, transformers, wordcloud, yaml
print("All requested packages imported; torch",torch.__version__,"CUDA build",torch.version.cuda)
assert torch.version.cuda is not None
PY
if command -v fc-list >/dev/null && fc-list :lang=zh | grep -m1 .; then
    echo 'Existing CJK font found'
else
    direct_probe 'https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf'
    curl -q --noproxy '*' --proxy '' -fSL --connect-timeout 10 --max-time 120 'https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf' -o "$F/assets/fonts/NotoSansCJKsc-Regular.otf.part"
    mv "$F/assets/fonts/NotoSansCJKsc-Regular.otf.part" "$F/assets/fonts/NotoSansCJKsc-Regular.otf"
fi
