#!/bin/bash
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_TRUSTED_HOST
export NO_PROXY='*' no_proxy='*' HF_HUB_DISABLE_TELEMETRY=1 PIP_CONFIG_FILE=/dev/null
direct_probe() {
  local url="$1" host addresses
  host=${url#https://}
  host=${host%%/*}
  addresses=$(getent ahostsv4 "$host" | awk '{print $1}' | sort -u) || return 1
  test -n "$addresses" || return 1
  python3 -c 'import ipaddress,sys; raise SystemExit(not all(ipaddress.ip_address(x).is_global for x in sys.argv[1:]))' $addresses || return 1
  printf 'DIRECT host=%s addresses=%s\n' "$host" "$(echo "$addresses" | paste -sd, -)"
  for addr in $addresses; do ip route get "$addr" | head -n1 || return 1; done
  curl -q --noproxy '*' --proxy '' --connect-timeout 8 --max-time 22 -sS -o /dev/null -w 'HTTPS response=%{http_code} remote=%{remote_ip}\n' "$url"
}
