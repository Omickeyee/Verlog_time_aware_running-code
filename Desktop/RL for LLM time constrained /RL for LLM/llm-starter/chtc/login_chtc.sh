#!/bin/zsh
if [ -f .env ]; then
    set -a          # export all variables
    source .env
    set +a
else
    echo "Error: .env file missing"
    exit 1
fi

USER=${CHTC_USER}
HOSTNAME="ap2001.chtc.wisc.edu"

SSH_OPTS="-o ControlMaster=auto -o ControlPath=~/.ssh/cm_%h_%p_%r -o ControlPersist=10m"

echo "Attempting to login as: ${USER} to ${HOSTNAME}"
ssh ${=SSH_OPTS} ${USER}@${HOSTNAME}