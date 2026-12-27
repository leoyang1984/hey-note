"""Pair Hey Note with the local Home Assistant instance using OAuth and macOS Keychain."""
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hey_note.home_assistant import BASE_URL, CLIENT_ID, KEYCHAIN_SERVICE, refresh_token


def main() -> None:
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    callback = CLIENT_ID + "/callback"
    url = BASE_URL + "/auth/authorize?" + urlencode({
        "client_id": CLIENT_ID, "redirect_uri": callback, "state": state,
        "response_type": "code", "code_challenge": challenge, "code_challenge_method": "S256",
    })
    done = False

    class Callback(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Never log a callback URL with an authorization code.

        def do_GET(self):
            nonlocal done
            path = urlsplit(self.path)
            if self.headers.get("Host") != urlsplit(CLIENT_ID).netloc:
                self.send_error(400)
                return
            if path.path == "/start":
                self.send_response(302)
                self.send_header("Location", url)
                self.end_headers()
                return
            params = parse_qs(path.query)
            if path.path != urlsplit(callback).path or params.get("state") != [state] or not params.get("code"):
                self.send_error(400)
                return
            with httpx.Client(trust_env=False, timeout=8) as client:
                response = client.post(BASE_URL + "/auth/token", data={
                    "grant_type": "authorization_code", "client_id": CLIENT_ID,
                    "code": params["code"][0], "code_verifier": verifier, "redirect_uri": callback,
                })
                if response.status_code != 200:
                    self.send_error(502, "Home Assistant authorization failed")
                    return
                token = response.json()["refresh_token"]
                if not re.fullmatch(r"[A-Za-z0-9._~-]+", token):
                    self.send_error(502, "Unexpected token format")
                    return
                # security reads the command from stdin, keeping secrets out of process arguments.
                command = f"add-generic-password -U -s {KEYCHAIN_SERVICE} -a localhost -w {token}\n"
                subprocess.run(["/usr/bin/security", "-i"], input=command, text=True,
                               capture_output=True, timeout=45, check=True)
                if not secrets.compare_digest(refresh_token(), token):
                    self.send_error(500, "Keychain verification failed")
                    return
            done = True
            self.send_response(303)
            self.send_header("Location", BASE_URL + "/")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()

    with HTTPServer(("127.0.0.1", urlsplit(CLIENT_ID).port), Callback) as server:
        deadline = time.monotonic() + 900
        server.timeout = 2
        print("Open http://127.0.0.1:48123/start in the browser on this Mac.", flush=True)
        while not done and time.monotonic() < deadline:
            server.handle_request()
    if not done:
        raise SystemExit("Authorization timed out.")
    print("Home Assistant authorization saved and verified in Keychain.")


if __name__ == "__main__":
    main()
