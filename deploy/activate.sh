#!/usr/bin/env bash
# Run as root with an already staged release and virtual environment.
set -euo pipefail
cd /srv/llm-viewer
version=${1:?Usage: activate.sh VERSION ENVIRONMENT}
environment=${2:?Missing environment name}
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ && $environment =~ ^env[0-9]+$ ]]
release=releases/$version
unit=llm-viewer.service
[[ -x $environment/bin/gunicorn && -f $release/frontend/dist/index.html ]]
[[ -f $release/deploy/$unit ]]
exec 9>/run/llm-viewer.lock
flock -n 9
old_release=$(readlink current)
old_env=$(readlink runtime)
[[ -f $old_release/deploy/$unit && -x $old_env/bin/gunicorn ]]
nginx -t

activate() {
    ln -sfn "$1" current.next
    ln -sfn "$2" runtime.next
    mv -Tf current.next current
    mv -Tf runtime.next runtime
    install -m 644 "$1/deploy/$unit" "/etc/systemd/system/$unit"
    systemctl daemon-reload
    systemctl restart "$unit"
}

rollback() {
    trap - ERR
    echo "Health check or activation failed; restoring previous release." >&2
    activate "$old_release" "$old_env"
    curl -fsS --retry-connrefused --retry 5 --retry-delay 1 --max-time 5 http://127.0.0.1:5051/get_avaliable >/dev/null
    exit 1
}

trap rollback ERR
set -E
activate "$release" "$environment"
curl -fsS --retry-connrefused --retry 5 --retry-delay 1 --max-time 5 \
    http://127.0.0.1:5051/get_avaliable >/dev/null
if [[ $version != 0.4.1 ]]; then
    curl -fsS --max-time 5 http://127.0.0.1:5051/readyz
    curl -fsS --max-time 5 -H 'Content-Type: application/json' \
        -d '{"model":"facebook/opt-125m","prompt":128,"output":8}' \
        http://127.0.0.1:5051/analyze >/dev/null
fi
trap - ERR
