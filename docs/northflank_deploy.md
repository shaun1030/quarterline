# Deploying QUARTERLINE to Northflank Sandbox (Free Tier)

QUARTERLINE is configured for Northflank Sandbox (2 always-on services + 1 PostgreSQL addon):
- Addon: `quarterline-db` (PostgreSQL 16)
- Service 1: `bot` (`Dockerfile.bot`, private worker running `quarterline-bot`)
- Service 2: `web` (`Dockerfile.web`, public HTTPS port `8000` running `quarterline-web`)

## 1. Push to GitHub
```bash
git init
git add .
git commit -m "Initial QUARTERLINE paper-trading bot"
git remote add origin https://github.com/<your-username>/quarterline.git
git push -u origin main
```

## 2. Create Northflank Project & Postgres Addon
1. Open the Northflank dashboard and create a Sandbox project named `quarterline`.
2. Create a PostgreSQL addon named `quarterline-db` on the free Sandbox tier.
3. Create a Secret Group named `quarterline-env`, link `quarterline-db`, and set:
   - `DATABASE_URL` = linked Postgres connection URI (auto-converted to `postgresql+asyncpg://`)
   - `STARTING_BANKROLL` = `500`
   - `DASHBOARD_PASSWORD` = strong password for phone/laptop dashboard login
   - `RAW_RETENTION_DAYS` = `14`
   - `LLM_API_KEY` = optional OpenAI-compatible key (leave empty for template fallbacks)
   - `LLM_BASE_URL` = `https://api.openai.com/v1`
   - `LLM_MODEL` = `gpt-4o-mini`

## 3. Deploy `bot` Service
1. Create a Combined Service named `bot` connected to your GitHub repo (`main`).
2. Select Dockerfile build with path `/Dockerfile.bot` and context `/`.
3. Do not expose any public ports; link the `quarterline-env` Secret Group.
4. Deploy on the free Sandbox compute tier.

## 4. Deploy `web` Service
1. Create a Combined Service named `web` connected to the same repo (`main`).
2. Select Dockerfile build with path `/Dockerfile.web` and context `/`.
3. Expose port `8000` (HTTP) publicly; link the `quarterline-env` Secret Group.
4. Deploy and open the generated public HTTPS URL on your phone or laptop, signing in with `DASHBOARD_PASSWORD`.

## 5. Nightly Research CLI
Run `nightly-review` from the `bot` service shell (or a scheduled job) to evaluate the past 24 hours, backtest up to 3 candidate challenger configs through the exact replay engine, and register only replay-improving challengers.
