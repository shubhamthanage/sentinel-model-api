#!/usr/bin/env bash
# Creates: key pair, security group (SSH + API port, only from YOUR current IP), one t3.micro instance with Docker.
# Run as an identity that may launch EC2 (your admin profile), NOT the restricted sentinel-user.
# Usage: AWS_PROFILE=default AWS_REGION=ap-south-1 ./scripts/ec2_up.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REGION="${AWS_REGION:-ap-south-1}"
TYPE="${INSTANCE_TYPE:-t3.micro}"
KEY=sentinel-api-key
SG_NAME=sentinel-api-sg
MYIP="$(curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')"
CIDR="${ALLOW_CIDR:-$MYIP/32}"
export AWS_DEFAULT_REGION="$REGION"

echo "Account: $(aws sts get-caller-identity --query Arn --output text)"
echo "Region: $REGION | type: $TYPE | allowed source: $CIDR"
[ -f .ec2_state ] && { echo "A .ec2_state file already exists. Run ./scripts/ec2_down.sh first."; exit 1; }

aws ec2 create-key-pair --key-name "$KEY" --query KeyMaterial --output text > "$KEY.pem"
chmod 400 "$KEY.pem"
echo "KEY=$KEY" > .ec2_state; echo "REGION=$REGION" >> .ec2_state

VPC="$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)"
SG="$(aws ec2 create-security-group --group-name "$SG_NAME" --description "SENTINEL API" --vpc-id "$VPC" \
      --query GroupId --output text)"
echo "SG=$SG" >> .ec2_state
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22   --cidr "$CIDR" >/dev/null
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 8000 --cidr "$CIDR" >/dev/null

AMI="$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
       --query Parameter.Value --output text)"
USERDATA='#!/bin/bash
dnf install -y docker
systemctl enable --now docker
usermod -aG docker ec2-user'

IID="$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name "$KEY" --security-group-ids "$SG" \
       --user-data "$USERDATA" --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=sentinel-api}]' \
       --query 'Instances[0].InstanceId' --output text)"
echo "INSTANCE=$IID" >> .ec2_state
echo "Launched $IID, waiting for it to run..."
aws ec2 wait instance-running --instance-ids "$IID"
IP="$(aws ec2 describe-instances --instance-ids "$IID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)"
echo "IP=$IP" >> .ec2_state

cat <<MSG

Instance running. Public IP: $IP
Wait about 60 seconds for Docker to install, then:

  ssh -i $KEY.pem ec2-user@$IP 'docker --version'
  ssh -i $KEY.pem ec2-user@$IP "mkdir -p ~/sentinel-api"
  scp -i $KEY.pem -r app models requirements.txt Dockerfile .dockerignore ec2-user@$IP:~/sentinel-api/
  ssh -i $KEY.pem ec2-user@$IP

Remember: ./scripts/ec2_down.sh deletes everything.
MSG
