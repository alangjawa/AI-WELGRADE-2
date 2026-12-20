"""Daily summary email for lecturers (GitHub Actions runs this; on the laptop: python daily_digest.py --dev [--force]).
Prints counts only, because the log of a public repository can be read by anyone."""
import os
import sys

import verify_core

KEYS = ("supabase_url", "supabase_key", "bucket", "gmail_user", "gmail_app_password", "app_url")
cfg = {k: os.environ.get("VERIFY_" + k.upper(), "") for k in KEYS}
dev = verify_core.dev_folder() if "--dev" in sys.argv else None
v = verify_core.build({} if dev else cfg, dev)
if v is None and not any(cfg.values() if dev else [cfg[k] for k in KEYS if k != "app_url"]):
    print("Verification is not set up yet: nothing to send.")
    sys.exit(0)
if v is None:
    sys.exit("Some verification secrets are missing.")
r = v.daily_digest(force="--force" in sys.argv)
print(f"pending {r['pending']}, emails sent {r['sent']}, failed {r['failed']}")
sys.exit(1 if r["failed"] else 0)
