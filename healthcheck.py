import os
import sys
import urllib.request

# Exit 0 if the API answers /health, exit 1 otherwise. Docker runs this every 30 seconds.
url = f"http://127.0.0.1:{os.environ.get('PORT', '8000')}/health"
try:
    urllib.request.urlopen(url, timeout=3)
except Exception:
    sys.exit(1)
