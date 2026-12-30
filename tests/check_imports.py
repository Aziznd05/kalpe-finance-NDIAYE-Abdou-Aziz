from pathlib import Path
from collections import Counter
from app.services.parsers import load_exports_bruts, dedup_by_id, parse_wave

folder = Path("data/exports_bruts")
rows, rejected, stats = load_exports_bruts(folder)
print("Fichiers lus :", stats["files"])
print("Transactions valides :", len(rows))
print("Doublons Wave supprimés (mars) :", stats["wave_dups_removed"])
print("Lignes rejetées :", len(rejected))
print("Par source :", Counter(r["source"] for r in rows))
print("Par user (top 10) :", Counter(r["user_id"] for r in rows).most_common(10))

# vérif spécifique dédup mars sur U0601
t1, _ = parse_wave(folder / "U0601_wave_2026T1.csv", "U0601")
mj, _ = parse_wave(folder / "U0601_wave_mars_juin.csv", "U0601")
merged, dups = dedup_by_id(t1 + mj)
assert len({r["transaction_id"] for r in merged}) == len(merged), "Doublon restant !"
print(f"U0601 Wave : T1={len(t1)}, mars-juin={len(mj)}, doublons mars retirés={dups}, total unique={len(merged)}")
