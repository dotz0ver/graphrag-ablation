"""Find companies appearing across all 3 categories in full 910-case dataset."""
import csv, json, re
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Known company name -> ticker mappings (from manifest unique_companies_sampled)
# We'll extract company header from references_joined (first 200 chars usually has it)
HEADER_RE = re.compile(
    r"\b(Apple|AAPL|Viatris|VTRS|Comcast|CMCSA|Applied Materials|AMAT|"
    r"Advanced Micro|AMD|Lululemon|LULU|Ross Stores|ROST|Campbell|CPB|"
    r"Cboe|CBOE|Warner Bros|WBD|Equinix|EQIX|Cisco|CSCO|CrowdStrike|CRWD|"
    r"Ulta|ULTA|Constellation Energy|CEG|IDEXX|MSFT|Microsoft|"
    r"Palo Alto|PANW|Nasdaq|NDAQ|Intel|INTC|Amazon|AMZN|"
    r"Medtronic|MDT|Pfizer|PFE|Johnson|JNJ|Alphabet|GOOGL|Meta|META|"
    r"Tesla|TSLA|Nvidia|NVDA|Honeywell|HON|CSX|Biogen|BIIB|"
    r"Amgen|AMGN|MolsonCoors|TAP|General Electric|GE\b|"
    r"Intuit|INTU|Nordson|NDSN|Olin|OI\b|Ulta Beauty)\b",
    re.IGNORECASE
)

# Canonical name map
CANONICAL = {
    "apple": "Apple (AAPL)", "aapl": "Apple (AAPL)",
    "viatris": "Viatris (VTRS)", "vtrs": "Viatris (VTRS)",
    "comcast": "Comcast (CMCSA)", "cmcsa": "Comcast (CMCSA)",
    "applied materials": "Applied Materials (AMAT)", "amat": "Applied Materials (AMAT)",
    "advanced micro": "AMD (AMD)", "amd": "AMD (AMD)",
    "lululemon": "Lululemon (LULU)", "lulu": "Lululemon (LULU)",
    "ross stores": "Ross Stores (ROST)", "rost": "Ross Stores (ROST)",
    "campbell": "Campbell Soup (CPB)", "cpb": "Campbell Soup (CPB)",
    "cboe": "Cboe Global (CBOE)",
    "warner bros": "Warner Bros. Discovery (WBD)", "wbd": "Warner Bros. Discovery (WBD)",
    "equinix": "Equinix (EQIX)", "eqix": "Equinix (EQIX)",
    "cisco": "Cisco (CSCO)", "csco": "Cisco (CSCO)",
    "crowdstrike": "CrowdStrike (CRWD)", "crwd": "CrowdStrike (CRWD)",
    "ulta beauty": "Ulta Beauty (ULTA)", "ulta": "Ulta Beauty (ULTA)",
    "constellation energy": "Constellation Energy (CEG)", "ceg": "Constellation Energy (CEG)",
    "idexx": "IDEXX Laboratories (IDEXX)",
    "msft": "Microsoft (MSFT)", "microsoft": "Microsoft (MSFT)",
    "palo alto": "Palo Alto Networks (PANW)", "panw": "Palo Alto Networks (PANW)",
    "nasdaq": "Nasdaq (NDAQ)", "ndaq": "Nasdaq (NDAQ)",
    "intel": "Intel (INTC)", "intc": "Intel (INTC)",
    "amazon": "Amazon (AMZN)", "amzn": "Amazon (AMZN)",
    "honeywell": "Honeywell (HON)", "hon": "Honeywell (HON)",
    "csx": "CSX Corporation (CSX)",
    "biogen": "Biogen (BIIB)", "biib": "Biogen (BIIB)",
    "amgen": "Amgen (AMGN)", "amgn": "Amgen (AMGN)",
    "general electric": "General Electric (GE)", "ge": "General Electric (GE)",
    "intuit": "Intuit (INTU)", "intu": "Intuit (INTU)",
    "nordson": "Nordson (NDSN)", "ndsn": "Nordson (NDSN)",
    "olin": "Olin Corporation (OI)", "oi": "Olin Corporation (OI)",
}

# company -> {category -> [case_ids]}
company_data = defaultdict(lambda: defaultdict(list))

with open(REPO_ROOT / "dataset" / "all_slices.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        cat  = row["category"]
        cid  = row["_id"]
        text = (row["references_joined"] or "")[:500].lower()

        matches = HEADER_RE.findall(text)
        seen = set()
        for m in matches:
            canon = CANONICAL.get(m.lower())
            if canon and canon not in seen:
                company_data[canon][cat].append(cid)
                seen.add(canon)

# Find companies in ALL 3 categories
target_cats = {"Financials", "Company overview", "Footnotes"}
all3 = {
    name: info
    for name, info in company_data.items()
    if set(info.keys()) >= target_cats
}

print(f"Companies found in ALL 3 categories: {len(all3)}")
for name, info in sorted(all3.items(), key=lambda x: -sum(len(v) for v in x[1].values())):
    counts = {c: len(v) for c, v in info.items()}
    print(f"  {name:40s}  {counts}")

# Top 5 by total cases
top5 = sorted(all3.items(), key=lambda x: -sum(len(v) for v in x[1].values()))[:5]
if len(top5) < 5:
    # fallback: 2-category companies
    two_cat = sorted(
        [(k, v) for k, v in company_data.items() if len(set(v.keys())) == 2],
        key=lambda x: -sum(len(v) for v in x[1].values())
    )
    top5 += two_cat[:5 - len(top5)]

print(f"\nTop 5 selected:")
for i, (name, info) in enumerate(top5, 1):
    print(f"  {i}. {name}")
    for cat, cids in sorted(info.items()):
        print(f"     {cat}: {len(cids)} cases  first={cids[0] if cids else '-'}")

# Save
out_path = Path(__file__).parent / "_cross_companies.json"
out = []
for name, info in top5:
    out.append({
        "company": name,
        "cats": sorted(info.keys()),
        "by_category": {cat: cids[:3] for cat, cids in info.items()},
    })
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(f"\nSaved {len(out)} companies to {out_path}")
