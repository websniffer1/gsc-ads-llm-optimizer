# src/email_utils.py
from __future__ import annotations
import os
import smtplib
import mimetypes
from email.message import EmailMessage
from pathlib import Path
from typing import Iterable, Optional, List

def _to_list(v: Optional[str | Iterable[str]]) -> List[str]:
    if not v:
        return []
    if isinstance(v, str):
        return [s.strip() for s in v.split(",") if s.strip()]
    return [str(x).strip() for x in v if str(x).strip()]

def _attach_file(msg: EmailMessage, file_path: Path) -> None:
    ctype, encoding = mimetypes.guess_type(str(file_path))
    if ctype is None or encoding is not None:
        ctype = "application/octet-stream"
    maintype, subtype = ctype.split("/", 1)
    with open(file_path, "rb") as f:
        msg.add_attachment(f.read(), maintype=maintype, subtype=subtype, filename=file_path.name)

def send_email_smtp(
    *,
    smtp_host: str,
    smtp_port: int = 587,
    smtp_user: Optional[str] = None,
    smtp_password: Optional[str] = None,
    from_addr: str,
    to_addrs: str | Iterable[str],
    subject: str,
    text_body: str,
    html_body: Optional[str] = None,
    attachments: Optional[Iterable[Path]] = None,
    timeout: int = 60,
) -> None:
    """Send a multipart email with optional attachments via SMTP (TLS)."""
    to_list = _to_list(to_addrs)
    if not to_list:
        raise ValueError("No recipients specified")
    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = ", ".join(to_list)
    msg["Subject"] = subject

    if html_body:
        msg.set_content(text_body)              # plain text fallback
        msg.add_alternative(html_body, subtype="html")
    else:
        msg.set_content(text_body)

    for p in (attachments or []):
        pth = Path(p)
        if pth.exists():
            _attach_file(msg, pth)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=timeout) as server:
        server.ehlo()
        if smtp_port in (587, 25):
            server.starttls()
            server.ehlo()
        if smtp_user and smtp_password:
            server.login(smtp_user, smtp_password)
        server.send_message(msg)
