"""Recorre los registros locales de MIT-BIH y exporta una comparación CSV."""
import argparse
import csv
from pathlib import Path

import wfdb

from ecg import analyze, reference_beats


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=Path, default=Path("files"))
    parser.add_argument("--out", type=Path, default=Path("resultados"))
    parser.add_argument("--channel", default="primero",
                        help="Nombre del canal, o primero para usar el primer canal disponible")
    parser.add_argument("--notch-hz", type=float, choices=[30, 60], default=60)
    parser.add_argument("--highpass-hz", type=float, default=0.5,
                        help="Corte del pasa altas en Hz")
    parser.add_argument("--seconds", type=float, help="Duración inicial. Por defecto, registro completo.")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds < 5:
        parser.error("--seconds debe ser al menos 5")

    headers = sorted(args.files.glob("*.hea"))
    if not headers:
        parser.error(f"No se encontraron archivos .hea en {args.files}")
    args.out.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []
    for header in headers:
        try:
            record = str(header.with_suffix(""))
            metadata = wfdb.rdheader(record)
            if args.channel != "primero" and args.channel not in metadata.sig_name:
                raise ValueError(f"Canal {args.channel} no disponible ({metadata.sig_name})")
            index = 0 if args.channel == "primero" else metadata.sig_name.index(args.channel)
            stop = metadata.sig_len
            if args.seconds is not None:
                stop = min(stop, round(args.seconds * metadata.fs))
            ecg = wfdb.rdrecord(record, channels=[index], sampto=stop).p_signal[:, 0]
            ann = wfdb.rdann(record, "atr")
            ref = reference_beats(ann, 0, len(ecg))
            for metrics, _, _ in analyze(ecg, metadata.fs, args.notch_hz, ref, highpass_hz=args.highpass_hz):
                rows.append({
                    "registro": header.stem, "canal": metadata.sig_name[index],
                    "fs_hz": metadata.fs, "duracion_s": len(ecg) / metadata.fs,
                    "notch_hz": args.notch_hz, "pasa_altas_hz": args.highpass_hz, "latidos_referencia": len(ref), **metrics,
                })
            print(f"{header.stem}: procesado")
        except (OSError, ValueError, IndexError, TypeError, EOFError) as exc:
            errors.append({"registro": header.stem, "motivo": str(exc)})
            print(f"{header.stem}: {exc}")

    for name, data in [("comparacion.csv", rows), ("incidencias.csv", errors)]:
        path = args.out / name
        if data:
            write_csv(path, data)
        else:
            path.unlink(missing_ok=True)
    print(f"{len(rows)//3}/{len(headers)} registros procesados. Resultados en {args.out}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
