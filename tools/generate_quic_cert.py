"""Generate a dev self-signed cert + key for the QUIC transport.

Pure Python (uses `cryptography`), no openssl shell-out. The cert covers the
common SAN list (`localhost`, `127.0.0.1`, `::1`, plus any extra `--san` you
pass) so the same file works for loopback smoke tests and for a private LAN
server.

Example:

    python3 tools/generate_quic_cert.py --out-dir configs/certs --san 192.168.1.10

This is **not** a production cert. For internet-facing deployments, mint a
proper cert from your CA (Let's Encrypt over TCP/443, or a private internal CA)
and point `quic.cert_file` / `quic.key_file` / `quic.ca_file` at it.
"""

from __future__ import annotations

import argparse
import datetime
import ipaddress
from collections.abc import Iterable
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a self-signed cert for QUIC dev")
    parser.add_argument(
        "--out-dir", default="configs/certs", help="directory to write server.pem / server.key into"
    )
    parser.add_argument("--cn", default="yolo-quic-dev", help="cert common name")
    parser.add_argument(
        "--san",
        action="append",
        default=[],
        metavar="HOST",
        help="extra subject-alt-name entry (DNS or IP); may repeat",
    )
    parser.add_argument("--days", type=int, default=365, help="validity period")
    return parser


def _general_names(values: Iterable[str]):
    from cryptography import x509

    names = []
    for raw in values:
        raw = raw.strip()
        if not raw:
            continue
        try:
            ip = ipaddress.ip_address(raw)
            names.append(x509.IPAddress(ip))
            continue
        except ValueError:
            pass
        names.append(x509.DNSName(raw))
    return names


def main() -> int:
    args = _build_parser().parse_args()
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError as exc:
        print(f"missing 'cryptography' package ({exc}); install it or use openssl manually")
        return 1

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_path = out_dir / "server.pem"
    key_path = out_dir / "server.key"

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, args.cn)])
    san_list = ["localhost", "127.0.0.1", "::1", *args.san]
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.UTC))
        .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=args.days))
        .add_extension(x509.SubjectAlternativeName(_general_names(san_list)), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(private_key=key, algorithm=hashes.SHA256())
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    key_path.chmod(0o600)
    print(f"wrote {cert_path}")
    print(f"wrote {key_path}")
    print(f"SANs: {', '.join(san_list)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
