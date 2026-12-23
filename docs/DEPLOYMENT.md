# Deployment

## Before you start

1. In Telegram, message **@BotFather**, send `/newbot`, and copy the token.
2. `cp .env.example .env`, then fill in the token, your numeric Telegram id and a hash secret:
   `python -c "import secrets; print(secrets.token_hex(32))"`
3. Keep `.env` off GitHub. If a token ever leaks, revoke it with `/revoke` in @BotFather.

Run only **one** copy of the bot per token. Two copies make Telegram return "Conflict" errors.

## AWS EC2 (recommended)

The bot uses long polling: it calls Telegram, so no inbound port or domain is needed.

1. Launch a small Ubuntu instance. In its security group, allow SSH from **your IP only**.
2. Install Docker using the [official steps](https://docs.docker.com/engine/install/ubuntu/).
3. Then:

```bash
git clone https://github.com/ManishKadem26/scamshield && cd scamshield
cp .env.example .env && nano .env && chmod 600 .env
docker compose up -d --build
docker compose logs -f bot
```

The API listens on `127.0.0.1:8000` only. View it from your laptop through a tunnel:
`ssh -L 8000:localhost:8000 ubuntu@<ip>`, then open <http://localhost:8000/docs>.

To publish the API, set `SCAMSHIELD_API_KEY` and put a TLS reverse proxy (Caddy or nginx) in front.
Behind a proxy, every request appears to come from the proxy, so all callers share one rate
limit until you run uvicorn with `--forwarded-allow-ips` set to the proxy's address.

**Update:** `git pull && docker compose up -d --build`

**Back up** (safe while running):

```bash
docker compose exec api python -c "import sqlite3; sqlite3.connect('/data/scamshield.db').backup(sqlite3.connect('/data/backup.db'))"
docker compose cp api:/data/backup.db .
```

Set an AWS budget alert so a forgotten instance doesn't surprise you.

## Render

* API: a **Web Service** from the Dockerfile. It reads Render's `PORT` automatically.
* Bot: a **Background Worker** from the same Dockerfile, with the start command `python -m scamshield.bot`.
* Each service has its own disk, so API and bot statistics are separate. Without a persistent disk
  at `/data`, all data is lost on every deploy. Check Render's current plans for both.

## AWS Lambda

Not a good fit as built: long polling needs a process that is always on, and SQLite needs a
persistent disk. Lambda would need a Telegram webhook and a hosted database.
