# src/s3_vector_store.py
from __future__ import annotations
from pathlib import Path
import logging

log = logging.getLogger(__name__)

def s3_upload_vector_store(local_index_path: Path, bucket: str, prefix: str):
    """
    Uploads FAISS index + sidecars to:
      s3://{bucket}/{prefix}/vector_store/{index|meta|dim}
    """
    import boto3
    s3 = boto3.client("s3")
    local_index_path = Path(local_index_path)

    # sidecars
    meta = local_index_path.with_suffix(".meta.json")
    dim  = local_index_path.with_suffix(".dim.json")

    base_key = f"{prefix}/vector_store"
    to_push = [local_index_path, meta, dim]

    pushed = 0
    for p in to_push:
        if not p or not p.exists():
            continue
        key = f"{base_key}/{p.name}"
        s3.upload_file(str(p), bucket, key)
        pushed += 1
    log.info("Uploaded %d vector store files to s3://%s/%s", pushed, bucket, base_key)


def s3_download_vector_store(bucket: str, prefix: str, local_dir: Path) -> bool:
    """
    Downloads vector_store/* from:
      s3://{bucket}/{prefix}/vector_store/*
    into local_dir, keeping filenames.
    Returns True if any file downloaded.
    """
    import boto3
    from botocore.exceptions import ClientError

    s3 = boto3.client("s3")
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    base_prefix = f"{prefix}/vector_store/"
    downloaded = False
    paginator = s3.get_paginator("list_objects_v2")
    try:
        for page in paginator.paginate(Bucket=bucket, Prefix=base_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                fname = key.split("/")[-1]
                out = local_dir / fname
                out.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, key, str(out))
                downloaded = True
    except ClientError as e:
        log.warning("Could not list/download vector store from s3://%s/%s: %s", bucket, base_prefix, e)
    if downloaded:
        log.info("Downloaded vector store into %s from s3://%s/%s", local_dir, bucket, base_prefix)
    return downloaded
