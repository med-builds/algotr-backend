# Hosting ALGOTr on Oracle Cloud

The root Compose file runs PostgreSQL, Redis, API, node, worker, scheduler,
and the terminal. Use the Oracle overlay to put authentication in front of the
terminal and API. The default binds only to the VM's loopback interface, so
there is no public Basic authentication over plaintext HTTP. This configuration
does not create a cloud resource or change billing.

## Configure

Install Docker and Compose v2.24+ on your VM, clone the repository and configure
the local environment file:

```bash
git clone https://github.com/med-builds/algotr-backend.git
cd algotr-backend
cp .env.example .env
```

Set these values in `.env` using a secure editor; never commit the file:

- `ALPACA_API_KEY` and `ALPACA_API_SECRET`: paper-account credentials.
- `ALPACA_PAPER=true`, `ALPACA_TRADING_MODE=paper`, `NODE_MODE=validate`.
- `POSTGRES_PASSWORD`: strong unique password.
- `API_AUTH_TOKEN`: strong independent random token shared by Caddy and API.
- `CADDY_USER` and `CADDY_PASSWORD_HASH`: terminal login; generate a bcrypt hash
  interactively using `docker run --rm -it caddy:2-alpine caddy hash-password`.
  Put the literal hash in single quotes in the Compose .env file to avoid
  interpolation of dollar signs.
- `SEC_CONTACT`: contact details as required for accessing SEC filings.

Start from the repository root:

```bash
docker compose -f docker-compose.yml -f deploy/oracle/docker-compose.yml up -d --build
```

Keep only SSH ingress open (preferably restricted to your own IP). On your
local machine, open an authenticated tunnel:

```bash
ssh -N -L 8080:127.0.0.1:8080 user@your-vm
```

Visit `http://127.0.0.1:8080/ui/` and authenticate with the terminal credentials.
Caddy replaces the browser Basic Authorization header with the internal API
Bearer credential after authentication. No internal token needs to be given to
the browser.

## Optional public HTTPS

Configure a DNS hostname pointing to the VM, set `CADDY_HOST` to that hostname,
and permit TCP 80 and 443 (optionally UDP 443 for HTTP/3). Start with all three
Compose files:

```bash
docker compose -f docker-compose.yml -f deploy/oracle/docker-compose.yml -f deploy/oracle/docker-compose.https.yml up -d --build
```

Visit the HTTPS hostname; HTTP redirects to HTTPS before authentication. Never
open direct API (8000) or frontend (8080) ingress. Existing plaintext public
deployments need to switch to the tunnel or HTTPS overlay and configure the
internal bearer token before using this version.

## Verification and limits

Use the frontend `pnpm smoke:paper` command with the authenticated tunnel or
HTTPS origin to verify read-only API contracts and broker paper identification.
Do not place test orders to verify access. A passing smoke is not trading
authorization, nor does it prove fills or profitability.

Keep the node in validate mode until all separate lifecycle, risk and Shariah
gates are satisfied; this deployment does not change any gate or enable live
trading. Back up the environment and persistent volumes, and verify the
current cloud provider limits before changing resources.
