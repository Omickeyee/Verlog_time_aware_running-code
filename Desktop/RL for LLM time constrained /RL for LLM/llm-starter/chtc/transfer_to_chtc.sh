#!/bin/bash
source .env

f=llm-starter

cd ../.. # cd just outside the repo

# 1. Create the tarballs
tar --exclude='.git' \
    --exclude='.idea'  \
    --exclude='Verlog' \
    -czvf ${f}.tar.gz $f

echo "Packaging local Verlog codebase from within ${f}..."
tar --exclude='.git' \
    --exclude='.idea'  \
    -czvf Verlog.tar.gz -C ${f} Verlog

USER=${CHTC_USER}
HOSTNAME="ap2001.chtc.wisc.edu"

# Enable SSH Multiplexing to avoid entering password/Duo 3 separate times
SSH_OPTS="-o ControlMaster=auto -o ControlPath=~/.ssh/cm_%h_%p_%r -o ControlPersist=10m"

echo "============================================"
echo "1. Transferring tarballs to CHTC Staging..."
echo "============================================"
scp $SSH_OPTS ${f}.tar.gz ${USER}@${HOSTNAME}:/staging/${USER}/
scp $SSH_OPTS Verlog.tar.gz ${USER}@${HOSTNAME}:/staging/${USER}/

echo "============================================"
echo "2. Syncing chtc folder to CHTC Home directory..."
echo "============================================"
# This safely mirrors the chtc folder (including .env) to your CHTC home directory
rsync -avz -e "ssh $SSH_OPTS" ${f}/chtc ${USER}@${HOSTNAME}:~/${f}/

# Clean up local tarballs
rm ${f}.tar.gz
rm Verlog.tar.gz

echo "Done! You can now run ./login_chtc.sh"