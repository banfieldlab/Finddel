"""Compare a Finddel VCF of the bundled example with its simulated truth (example/truth.tsv).

Usage: python example/check_example.py <example.finddel.vcf> <truth.tsv>

A truth event is found when a PASS record of the same type has both breakpoints within TOL_POS bp and its length
within TOL_LEN bp. Truth coordinates are 1-based closed (INS: start = end = the base before the insertion); in the
VCF, POS is the base before the event, so a DEL / REP starts at POS + 1 and an INS sits at POS. Exit status 0 when
every truth event is found and no other PASS record is written, 1 otherwise.
"""
import re
import sys

TOL_POS = 10
TOL_LEN = 10


def read_vcf(path):
    recs = []
    for line in open(path):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        info = dict(kv.split("=", 1) if "=" in kv else (kv, "") for kv in f[7].split(";"))
        typ = info["SVTYPE"]
        pos = int(f[1])
        recs.append({
            "id": f[2], "contig": f[0], "type": typ, "filter": f[6],
            "start": pos if typ in ("INS", "BND") else pos + 1,
            "end": int(info.get("END", pos)),
            "deleted": abs(int(info["SVLEN"])) if typ == "DEL" else (int(info["END"]) - pos if typ == "REP" else 0),
            "inserted": int(info.get("INSLEN", 0)),
            "af": info.get("AF", "."), "support": info.get("SUPPORT", "."),
            "closure": re.sub(r"_.*", "", info.get("CLOSURE", ".")) if typ in ("INS", "REP") else ".",
        })
    return recs


def main():
    vcf, truth_path = sys.argv[1:3]
    recs = read_vcf(vcf)
    passed = [r for r in recs if r["filter"] == "PASS"]
    rows = [dict(zip(("contig", "start", "end", "type", "size", "ins_size", "af"), l.rstrip("\n").split("\t")))
            for l in list(open(truth_path))[1:] if l.strip()]
    used, found = set(), 0
    print(f"{'truth':<41} | Finddel record")
    print(f"{'type':<5} {'start':<8} {'end':<8} {'deleted':<8} {'inserted':<8} | {'id':<16} {'start':<10} {'end':<8} "
          f"{'deleted':<8} {'inserted':<9} {'AF':<6} {'support':<8} result")
    for t in rows:
        deleted = int(t["size"]) if t["type"] in ("DEL", "REP") else 0
        inserted = int(t["ins_size"])
        hit = next((r for r in passed if r["id"] not in used and r["contig"] == t["contig"] and r["type"] == t["type"]
                    and abs(r["start"] - int(t["start"])) <= TOL_POS and abs(r["end"] - int(t["end"])) <= TOL_POS
                    and abs(r["deleted"] - deleted) <= TOL_LEN and abs(r["inserted"] - inserted) <= TOL_LEN), None)
        left = f"{t['type']:<5} {t['start']:<8} {t['end']:<8} {deleted:<8} {inserted:<8}"
        if hit:
            used.add(hit["id"]); found += 1
            print(f"{left} | {hit['id']:<16} {hit['start']:<10} {hit['end']:<8} {hit['deleted']:<8} {hit['inserted']:<9} "
                  f"{hit['af']:<6} {hit['support']:<8} found")
        else:
            print(f"{left} | {'-':<16} {'-':<10} {'-':<8} {'-':<8} {'-':<9} {'-':<6} {'-':<8} MISSING")
    extra = [r for r in passed if r["id"] not in used]
    for r in extra:
        print(f"{'(not in the truth)':<41} | {r['id']:<16} {r['start']:<10} {r['end']:<8} {r['deleted']:<8} "
              f"{r['inserted']:<9} {r['af']:<6} {r['support']:<8} EXTRA")
    ok = found == len(rows) and not extra
    print(f"\n{found} of {len(rows)} simulated events found, {len(extra)} other PASS record(s), "
          f"{len(recs) - len(passed)} record(s) with a filter: {'example OK' if ok else 'example FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
