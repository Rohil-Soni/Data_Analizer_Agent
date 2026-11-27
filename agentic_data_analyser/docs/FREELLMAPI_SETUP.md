# Running freellmapi locally

All LLM traffic from the analyser goes to a **local freellmapi** instance: an
OpenAI-compatible router over the free tiers of several providers. The analyser talks
to it with the `openai` SDK at `http://localhost:3001/v1`; no provider SDKs are used.

Commands below are for **fish** (the user's shell) on Arch Linux. Lines that need
`sudo` are yours to run.

## Option A — Docker (recommended)

```fish
sudo pacman -S --needed docker docker-compose openssl
sudo systemctl enable --now docker
sudo usermod -aG docker $USER        # then log out and back in once
git clone https://github.com/tashfeenahmed/freellmapi.git ~/freellmapi
cd ~/freellmapi
printf "ENCRYPTION_KEY=%s\nPORT=3001\n" (openssl rand -hex 32) > .env
docker compose up -d
docker compose logs -f freellmapi    # Ctrl+C to stop following
```

Dashboard: <http://localhost:3001>

## Option B — from source

```fish
sudo pacman -S --needed nodejs npm git
git clone https://github.com/tashfeenahmed/freellmapi.git ~/freellmapi
cd ~/freellmapi; npm install
printf "ENCRYPTION_KEY=%s\nPORT=3001\n" (node -e 'console.log(require("crypto").randomBytes(32).toString("hex"))') > .env
npm run dev
```

API on `:3001`, dashboard on <http://localhost:5173>.

`scripts/start_freellmapi.sh docker` (or `source`) does the clone / `.env` / start steps
for you (run it with `bash`, it is not a fish script).

## First run (needs you, in the browser)

1. Open the dashboard and create the account.
2. On **Keys**, add provider API keys. All of these have free tiers:
   Google AI Studio (Gemini), Groq, Cerebras, OpenRouter, Mistral.
3. Order the **Fallback Chain** (put the providers whose models call tools best first).
4. Copy the unified `freellmapi-…` key into this project's `.env` as `LLM_API_KEY`.

Then check the connection and pick a model:

```fish
source .venv/bin/activate.fish
python scripts/check_llm.py
```

It prints a ranking of models by how reliably they call our tools, and recommends a
`LLM_MODEL=` line to paste into `.env`.

## Notes

- Keep `ENCRYPTION_KEY` stable: changing it makes the stored provider keys unreadable.
- The Docker container binds to `127.0.0.1` by default — good, it stays private.
- Update with `docker compose pull && docker compose up -d`.
- freellmapi describes itself as a tool for personal experimentation. Free tiers change
  without notice and daily caps reset at UTC midnight; `X-Routed-Via` in our traces shows
  which provider/model answered each call.
