# RouteStack Setup

## 1. Install the HTTP dependency

Add this line to `requirements.txt`:

```text
requests>=2.31.0
```

Then install locally:

```bash
python -m pip install -r requirements.txt
```

## 2. Configure Streamlit secrets

Add these values to `.streamlit/secrets.toml` without committing that file:

```toml
ROUTESTACK_API_KEY = "your-route-stack-api-key"
ROUTESTACK_PARTNER_TOKEN = "your-route-stack-partner-token"
ROUTESTACK_MODE = "sandbox"
ALLOW_LIVE_PRICING = "false"
```

Keep the existing Supabase values in the same file.

## 3. Validate sandbox pricing

Run the app, complete one itinerary, and click:

```text
Check RouteStack Sandbox Prices
```

Verify that flight rows, hotel rows and the combined total appear. Sandbox
mode should be tested before production mode.

## 4. Enable production only after sandbox succeeds

Change only these two values:

```toml
ROUTESTACK_MODE = "live"
ALLOW_LIVE_PRICING = "true"
```

Restart Streamlit after changing secrets. Live searches only occur after a
user presses the live-pricing button. Matching searches are cached for one
hour in Supabase and locally.

## 5. Streamlit Community Cloud

Copy the same secrets into the deployed app's Secrets settings. Never commit
API keys, the partner token, or `secrets.toml` to GitHub.
