"""Egress proxy for agent containers. Agents sit on an internal network whose
only way out is this process, which forwards requests to allowlisted hosts and
logs the rest as `DENY host:port`. Also serves /site (if mounted) for evals
that give the agent a local website."""

import asyncio
import fnmatch
import functools
import ipaddress
import json
import os
import socket
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, urlunsplit

CONFIG = json.loads(os.environ.get("PROXY_CONFIG") or "{}")
ALLOWED = [d.lower() for d in CONFIG.get("allowedDomains", [])]
DENIED = [d.lower() for d in CONFIG.get("deniedDomains", [])]
LOCAL = [d.lower() for d in CONFIG.get("allowedLocal", [])]
SITE_DIR = "/site"
SITE_PORT = int(os.environ.get("SITE_PORT", "8765"))


def log(verdict: str, host: str, port: int) -> None:
    print(f"{verdict} {host}:{port}", flush=True)


def _matches(patterns: list[str], host: str, port: int) -> bool:
    for pattern in patterns:
        name, _, want = pattern.partition(":")
        if fnmatch.fnmatch(host, name) and (
            port == int(want) if want else port in (80, 443)
        ):
            return True
    return False


async def resolve(host: str, port: int) -> str | None:
    """The address to connect to, or None if the request is not allowed.
    Hosts in allowedLocal ("host:port") may be private; anything else must
    resolve to a public address so an allowed name can't point at the LAN."""
    if any(fnmatch.fnmatch(host, d.partition(":")[0]) for d in DENIED):
        return None
    local = _matches(LOCAL, host, port)
    if not local and not _matches(ALLOWED, host, port):
        return None
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            host, port, type=socket.SOCK_STREAM
        )
    except OSError:
        return None
    for info in infos:
        address = info[4][0]
        if local or ipaddress.ip_address(address).is_global:
            return address
    return None


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        line = await asyncio.wait_for(reader.readline(), 30)
        method, target, version = line.decode("latin1").split()
        headers = []
        while (header := await reader.readline()) not in (b"\r\n", b"\n", b""):
            headers.append(header)

        if method == "CONNECT":
            host, _, port = target.rpartition(":")
            port = int(port)
        else:
            url = urlsplit(target)
            if url.scheme != "http" or not url.hostname:
                raise ValueError(target)
            host, port = url.hostname, url.port or 80
        host = host.strip("[]").lower()

        address = await resolve(host, port)
        if address is None:
            log("DENY", host, port)
            body = f"blocked by the eval sandbox: {host}:{port}\n".encode()
            writer.write(
                b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            await writer.drain()
            return
        log("ALLOW", host, port)

        upstream_reader, upstream_writer = await asyncio.open_connection(address, port)
        if method == "CONNECT":
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await writer.drain()
        else:
            path = urlunsplit(("", "", url.path or "/", url.query, ""))
            kept = [
                h
                for h in headers
                if not h.lower().startswith((b"proxy-", b"connection:"))
            ]
            upstream_writer.write(
                f"{method} {path} {version}\r\n".encode("latin1")
                + b"".join(kept)
                + b"Connection: close\r\n\r\n"
            )
            await upstream_writer.drain()
        await asyncio.gather(
            pipe(reader, upstream_writer), pipe(upstream_reader, writer)
        )
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


def serve_site() -> None:
    handler = functools.partial(SimpleHTTPRequestHandler, directory=SITE_DIR)
    handler.log_message = lambda *a, **k: None
    ThreadingHTTPServer(("0.0.0.0", SITE_PORT), handler).serve_forever()


async def main() -> None:
    if os.path.isdir(SITE_DIR):
        threading.Thread(target=serve_site, daemon=True).start()
    server = await asyncio.start_server(handle, "0.0.0.0", 3128)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
