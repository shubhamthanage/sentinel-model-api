#!/usr/bin/env bash
# TERMINATES (deletes) the instance, then removes the security group, key pair and local .pem. Safe to re-run.
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f .ec2_state ] || { echo "No .ec2_state file: nothing to delete."; exit 0; }
# shellcheck disable=SC1091
source .ec2_state
export AWS_DEFAULT_REGION="$REGION"

if [ -n "${INSTANCE:-}" ]; then
  echo "Terminating $INSTANCE ..."
  aws ec2 terminate-instances --instance-ids "$INSTANCE" --query 'TerminatingInstances[0].CurrentState.Name' --output text
  aws ec2 wait instance-terminated --instance-ids "$INSTANCE" && echo "instance terminated"
fi
if [ -n "${SG:-}" ]; then
  for i in 1 2 3 4 5 6; do
    aws ec2 delete-security-group --group-id "$SG" 2>/dev/null && { echo "security group deleted"; break; } \
      || { echo "security group still in use, retrying ($i/6)..."; sleep 10; }
  done
fi
[ -n "${KEY:-}" ] && aws ec2 delete-key-pair --key-name "$KEY" && echo "key pair deleted"
rm -f "${KEY:-sentinel-api-key}.pem" .ec2_state

echo; echo "Check: instances still pending/running with the name sentinel-api (must be empty):"
aws ec2 describe-instances --filters Name=tag:Name,Values=sentinel-api Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output text
echo "(done)"
