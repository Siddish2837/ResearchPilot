# Deploying ResearchPilot online (free)

The online version runs on **Streamlit Community Cloud**. Langflow can't be hosted for free, so online the app
runs the **same component files** (`components/*.py`) directly, in the same order as the `08 Full Report` flow
(`app/pipeline.py`). Locally, with `LANGFLOW_FLOW_ID` and `LANGFLOW_API_KEY` in `.env`, the app still uses Langflow.

| | Local | Online |
|---|---|---|
| Pipeline | Langflow Desktop flow | `app/pipeline.py` (same component code) |
| Settings | `.env` | Community Cloud → Secrets |
| Sign-in | none | Google |
| Groq key | Langflow Global Variable | each user's own key, or one free review per day on yours |

## 1. Sync the writer prompt
`prompts/report_prompt.txt` is the online writer's prompt. Make it match your Langflow **report prompt** node:
open the node in Langflow, copy the whole template, and paste it into the file. Keep `{topic}`, `{plan}` and `{papers}`.

## 2. Push to GitHub
Check that `git status` does **not** list `.env` or `.streamlit/secrets.toml`, then push.

## 3. Google sign-in (Google Cloud, free)
Go to **console.cloud.google.com/auth/overview** and create or select a project.
1. **Branding**: app name `ResearchPilot`, your support email, Authorized domain `example.com`. Save.
2. **Audience**: External. While the status is *Testing*, add your own Gmail under **Test users**.
3. **Clients → Create client**: type **Web application**. Under **Authorized redirect URIs** add
   `http://localhost:8501/oauth2callback`. Create, then copy the **Client ID** and **Client secret**.

## 4. Deploy on Streamlit Community Cloud
1. Go to **share.streamlit.io**, sign in with GitHub, and select **Create app**.
2. Repository: your ResearchPilot repo, branch `main`, main file path **`app/app.py`**.
3. Pick an app URL, e.g. `researchpilot-aruu`.
4. **Advanced settings**: Python **3.12**, and paste your secrets (format in `.streamlit/secrets.toml.example`):
   your `GROQ_API_KEY`, `OPENALEX_API_KEY`, and the `[auth]` block, with
   `redirect_uri = "https://YOUR-APP.streamlit.app/oauth2callback"` and a long random `cookie_secret`.
5. **Deploy**. The first build takes a few minutes.

## 5. Finish Google sign-in
1. Google Cloud → **Clients** → your client → add `https://YOUR-APP.streamlit.app/oauth2callback` → Save.
2. Open the app and sign in with your test-user Gmail.
3. When it works, Google Cloud → **Audience** → **Publish app**, so anyone with a Google account can sign in.

## How it behaves online
- Every visitor must sign in with Google.
- Each signed-in person gets **1 free review per day** on your Groq key (max **20 per day** in total).
  Change this with `FREE_REVIEWS_PER_USER_PER_DAY` and `FREE_REVIEWS_TOTAL_PER_DAY`.
- After that, users paste their own free Groq key. It's kept only for that browser tab and is never saved.
- At most 2 reviews run at the same time; others wait their turn (`MAX_PARALLEL_REVIEWS`).
- Each person sees only their own past reviews. They're cleared when the app restarts, so users should download reviews.
- Free-review counts also reset when the app restarts.
- Community Cloud puts apps to sleep when nobody uses them; the first visit after that takes a minute to wake up.

## Updating
Push to GitHub and the app redeploys by itself. Change secrets in the app's **Settings → Secrets**.

## Never set these online
- `OWNER_MODE=1`: lets anyone use your Groq key without signing in (local testing only).
- `RESEARCHPILOT_DEV=1`: shows technical logs.
- `LANGFLOW_*`: the online app has no Langflow to connect to.
