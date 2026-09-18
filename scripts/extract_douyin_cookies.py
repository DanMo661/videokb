"""从本地抖音客户端（Chromium 内核）解密 douyin 会话 cookie。

DPAPI 走 PowerShell .NET ProtectedData（ctypes 方式会原生崩溃），
AES-GCM cookie 解密在 Python 侧完成。

用法: .venv/Scripts/python.exe scripts/extract_douyin_cookies.py
输出: data/douyin_cookies.json（gitignore 内，勿提交）
"""
import base64
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ROOT = Path(__file__).resolve().parent.parent
LS = Path(r"C:/Users/Administrator/AppData/Roaming/douyin/Local State")
COOKIES = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(r"C:/Users/Administrator/AppData/Roaming/douyin/Network/Cookies")
OUT = ROOT / "data" / "douyin_cookies.json"

PS_UNPROTECT = r"""
Add-Type -AssemblyName System.Security
$b64 = [Console]::In.ReadToEnd().Trim()
$raw = [Convert]::FromBase64String($b64)
$dec = [System.Security.Cryptography.ProtectedData]::Unprotect($raw, $null, 'CurrentUser')
[Console]::Out.Write([Convert]::ToBase64String($dec))
"""


def dpapi_unprotect_b64(raw: bytes) -> bytes:
    """DPAPI 解密（经 PowerShell，CurrentUser 作用域）。"""
    ps = subprocess.run(
        ["powershell", "-NoProfile", "-Command", PS_UNPROTECT],
        input=base64.b64encode(raw), capture_output=True, check=True, timeout=60)
    return base64.b64decode(ps.stdout.decode().strip())


def main() -> None:
    key_enc_full = base64.b64decode(
        json.loads(LS.read_text(encoding="utf-8"))["os_crypt"]["encrypted_key"])
    assert key_enc_full[:5] == b"DPAPI", "加密密钥前缀异常"
    aes_key = dpapi_unprotect_b64(key_enc_full[5:])
    print(f"AES key 解出: {len(aes_key)} bytes")

    tmp = Path(tempfile.gettempdir()) / "dy_cookies_copy.db"
    try:
        shutil.copy2(COOKIES, tmp)
        db = sqlite3.connect(tmp)
    except PermissionError:
        # 客户端排他锁定时：先试裸读复制，再退 immutable 免锁读
        try:
            tmp.write_bytes(COOKIES.read_bytes())
            db = sqlite3.connect(tmp)
        except PermissionError:
            db = sqlite3.connect(f"file:///{COOKIES.as_posix()}?immutable=1", uri=True)
    rows = db.execute(
        "SELECT host_key, name, encrypted_value, value FROM cookies "
        "WHERE host_key LIKE '%douyin%'").fetchall()
    print(f"douyin 相关 cookie: {len(rows)} 条")

    out: dict = {}
    skipped = 0
    for host, name, enc, plain in rows:
        val = plain or ""
        try:
            if enc[:3] in (b"v10", b"v11"):
                val = AESGCM(aes_key).decrypt(
                    enc[3:15], enc[15:], None).decode("utf-8", errors="replace")
            elif enc[:3] == b"v20":
                # App-Bound 加密，当前客户端未启用，留空处理
                val = ""
                skipped += 1
            elif enc:
                val = dpapi_unprotect_b64(enc).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - 单条失败不影响整体
            skipped += 1
            val = ""
        if val:
            out.setdefault(host, {})[name] = val

    OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    for host, names in out.items():
        print(f"  {host}: {len(names)} 条 -> {sorted(names.keys())[:14]}")
    print(f"跳过 {skipped} 条（解密失败或 App-Bound）")
    print(f"已存 {OUT}（gitignore 内，勿提交）")


if __name__ == "__main__":
    main()
