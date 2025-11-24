# src/email_utils.py
from __future__ import annotations
import os
import smtplib
import mimetypes
from email.message import EmailMessage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.mime.base import MIMEBase
from email import encoders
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
    inline_images: Optional[List[tuple[str, Path]]] = None,
    attachments: Optional[Iterable[Path]] = None,
    max_single_attachment_mb: int = 8,
    max_total_attachments_mb: int = 18,
    timeout: int = 60,
) -> None:
    """
    Send a multipart email with optional inline images and attachments via SMTP (TLS).
    
    Args:
        inline_images: List of (content_id, image_path) tuples for inline images.
                      Reference in HTML as: <img src="cid:content_id">
        max_single_attachment_mb: Maximum size for a single attachment (MB)
        max_total_attachments_mb: Maximum total size for all attachments (MB)
    """
    to_list = _to_list(to_addrs)
    if not to_list:
        raise ValueError("No recipients specified")
    
    # Size limits in bytes
    max_single = max_single_attachment_mb * 1024 * 1024
    max_total = max_total_attachments_mb * 1024 * 1024
    
    # If we have inline images, use MIMEMultipart for better control
    if inline_images and html_body:
        msg = MIMEMultipart('mixed')
        msg['From'] = from_addr
        msg['To'] = ", ".join(to_list)
        msg['Subject'] = subject
        
        # Create the body with related images
        msg_related = MIMEMultipart('related')
        
        # Add alternative text/html
        msg_alternative = MIMEMultipart('alternative')
        msg_alternative.attach(MIMEText(text_body, 'plain'))
        msg_alternative.attach(MIMEText(html_body, 'html'))
        msg_related.attach(msg_alternative)
        
        # Attach inline images with Content-ID
        for cid, img_path in (inline_images or []):
            if not img_path.exists():
                continue
            
            try:
                with open(img_path, 'rb') as f:
                    img_data = f.read()
                
                # Determine image type
                img_type = img_path.suffix.lower().lstrip('.')
                if img_type == 'jpg':
                    img_type = 'jpeg'
                
                img = MIMEImage(img_data, _subtype=img_type)
                img.add_header('Content-ID', f'<{cid}>')
                img.add_header('Content-Disposition', 'inline', filename=img_path.name)
                msg_related.attach(img)
            except Exception as e:
                # Log but don't fail the entire email
                print(f"Warning: Could not attach inline image {img_path}: {e}")
        
        msg.attach(msg_related)
        
        # Add regular attachments with size checks
        total_size = 0
        for p in (attachments or []):
            pth = Path(p)
            if not pth.exists():
                continue
            
            file_size = pth.stat().st_size
            
            # Check single file size
            if file_size > max_single:
                print(f"Warning: Skipping attachment {pth.name} (size {file_size / 1024 / 1024:.1f}MB exceeds limit)")
                continue
            
            # Check total size
            if total_size + file_size > max_total:
                print(f"Warning: Skipping attachment {pth.name} (would exceed total size limit)")
                continue
            
            try:
                ctype, encoding = mimetypes.guess_type(str(pth))
                if ctype is None or encoding is not None:
                    ctype = 'application/octet-stream'
                
                maintype, subtype = ctype.split('/', 1)
                
                with open(pth, 'rb') as f:
                    attachment = MIMEBase(maintype, subtype)
                    attachment.set_payload(f.read())
                    encoders.encode_base64(attachment)
                    attachment.add_header('Content-Disposition', 'attachment', filename=pth.name)
                    msg.attach(attachment)
                    total_size += file_size
            except Exception as e:
                print(f"Warning: Could not attach file {pth}: {e}")
        
        # Send using the MIMEMultipart message
        with smtplib.SMTP(smtp_host, smtp_port, timeout=timeout) as server:
            server.ehlo()
            if smtp_port in (587, 25):
                server.starttls()
                server.ehlo()
            if smtp_user and smtp_password:
                server.login(smtp_user, smtp_password)
            server.sendmail(from_addr, to_list, msg.as_string())
    
    else:
        # Use simpler EmailMessage for basic emails without inline images
        msg = EmailMessage()
        msg["From"] = from_addr
        msg["To"] = ", ".join(to_list)
        msg["Subject"] = subject

        if html_body:
            msg.set_content(text_body)              # plain text fallback
            msg.add_alternative(html_body, subtype="html")
        else:
            msg.set_content(text_body)

        # Add attachments with size checks
        total_size = 0
        for p in (attachments or []):
            pth = Path(p)
            if not pth.exists():
                continue
            
            file_size = pth.stat().st_size
            
            if file_size > max_single:
                print(f"Warning: Skipping attachment {pth.name} (size {file_size / 1024 / 1024:.1f}MB exceeds limit)")
                continue
            
            if total_size + file_size > max_total:
                print(f"Warning: Skipping attachment {pth.name} (would exceed total size limit)")
                continue
            
            try:
                _attach_file(msg, pth)
                total_size += file_size
            except Exception as e:
                print(f"Warning: Could not attach file {pth}: {e}")

        with smtplib.SMTP(smtp_host, smtp_port, timeout=timeout) as server:
            server.ehlo()
            if smtp_port in (587, 25):
                server.starttls()
                server.ehlo()
            if smtp_user and smtp_password:
                server.login(smtp_user, smtp_password)
            server.send_message(msg)