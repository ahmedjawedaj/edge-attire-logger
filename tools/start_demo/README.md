# EdgeLog Start Demo (laptop → Pi)

Location: `tools/start_demo/` in this repo.

## One-time setup

```bash
cd tools/start_demo
cp -n config.env.example config.env
chmod 600 config.env
nano config.env   # set PI_PASSWORD=… or leave empty after ssh-copy-id
```

Recommended (no password in file):

```bash
ssh-copy-id pi@pi5.local
# leave PI_PASSWORD= empty in config.env
```

`config.env` is gitignored — do not commit secrets.

### Local vs remote (another network)

Keep **`ACCESS_MODE=local`** and `pi5.local` on the same Wi‑Fi.

Off the local network, install Tailscale on Pi + laptop, then set:

```bash
ACCESS_MODE=remote
PI_HOST_REMOTE=pi5-remote          # Tailscale MagicDNS or 100.x IP
DASH_URL_REMOTE=http://pi5-remote:8090/
```

SSH aliases: [ssh_config.snippet](ssh_config.snippet)

## Run

```bash
./tools/start_demo/start_demo.sh
./tools/start_demo/stop_demo.sh
```

Or double-click `Start_EdgeLog_Demo.desktop` / `Stop_EdgeLog_Demo.desktop` in this folder.

Opens the dashboard URL from `config.env` after starting VLM + dashboard + camera on the Pi.
