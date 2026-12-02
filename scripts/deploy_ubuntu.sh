#!/usr/bin/env bash
# One-command production deployment script for Ubuntu (22.04 / 24.04 LTS).
# Usage:
#   sudo bash scripts/deploy_ubuntu.sh scribe.yourdomain.com

set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Please run with sudo: sudo bash scripts/deploy_ubuntu.sh <your-domain>"
  exit 1
fi

DOMAIN="${1:-}"
if [[ -z "${DOMAIN}" ]]; then
  read -rp "Enter your domain name (e.g. scribe.yourdomain.com): " DOMAIN
fi
if [[ -z "${DOMAIN}" ]]; then
  echo "Error: A domain name pointing to this server is required for HTTPS."
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

echo "==> [1/6] Configuring firewall (SSH 22, HTTP 80, HTTPS 443)..."
if command -v ufw >/dev/null 2>&1; then
  ufw allow 22/tcp >/dev/null
  ufw allow 80/tcp >/dev/null
  ufw allow 443/tcp >/dev/null
  ufw --force enable >/dev/null
fi

echo "==> [2/6] Installing prerequisites (python3, curl, Docker)..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl python3 ca-certificates >/dev/null

if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sh
fi
systemctl enable --now docker >/dev/null 2>&1 || true

echo "==> [3/6] Preparing production .env secrets..."
if [[ ! -f ".env" ]]; then
  python3 scripts/generate_prod_env.py --domain "${DOMAIN}" --output .env
  chmod 600 .env
else
  echo "    Existing .env found — keeping your current secrets."
fi

COMPOSE_CMD=(docker compose --env-file .env -f docker/docker-compose.yml -f docker/docker-compose.prod.yml)

echo "==> [4/6] Building and starting Postgres, HAPI FHIR R4, API+UI, and Caddy HTTPS..."
"${COMPOSE_CMD[@]}" up -d --build

echo "==> [5/6] Waiting for Postgres and API to become ready..."
for _ in $(seq 1 30); do
  if "${COMPOSE_CMD[@]}" exec -T certiflow-api curl -fsS http://localhost:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

echo "==> [6/6] Seeding RxNorm, SNOMED CT, and LOINC terminology concepts..."
"${COMPOSE_CMD[@]}" exec -T certiflow-api python scripts/seed_terminology_db.py

AUTH_KEY="$(grep -E '^CERTIFLOW_API_AUTH_KEY=' .env | cut -d'=' -f2- || true)"

echo ""
echo "=================================================================="
echo " CertiFlow Health is deployed!"
echo "=================================================================="
echo " Live URL : https://${DOMAIN}/"
echo " API Docs : https://${DOMAIN}/docs"
echo " Auth Key : ${AUTH_KEY}"
echo ""
echo " Next:"
echo "  1. Open https://${DOMAIN}/ in your browser."
echo "  2. Paste the Auth Key above into 'Authentication Required' -> Unlock."
echo "  3. (Optional) To enable OpenAI/Anthropic/Deepgram, edit .env and re-run:"
echo "     sudo bash scripts/deploy_ubuntu.sh ${DOMAIN}"
echo "=================================================================="
