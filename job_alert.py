import json, os, re, requests, datetime, html
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------- SETTINGS ----------
CANDIDATES = [
    "gitlab", "remotecom", "remote", "deel", "oyster", "papayaglobal", "multiplier",
    "velocityglobal", "rippling", "lattice", "cultureamp", "15five", "gem", "ashbyhq",
    "greenhouse", "lever", "hibob", "personio", "factorial", "justworks", "gusto",
    "zenefits", "betterup", "toptal", "turing", "andela", "crossover", "wikimedia",
    "mozilla", "canonical", "sourcegraph", "grafana", "posthog", "supabase", "vercel",
    "webflow", "airtable", "calendly", "miro", "loom", "zapier", "doist", "buffer",
    "hotjar", "toggl", "automattic", "close", "hubspot", "elastic", "mongodb",
    "stripe", "databricks", "coinbase", "cloudflare", "datadog", "twilio", "okta",
    "pagerduty", "asana", "dropbox", "figma", "brex", "airbnb", "samsara", "palantir",
    "plaid", "spotify", "notion", "ramp", "linear", "openai",
]
TITLE_INCLUDE = ["hr", "human resources", "people", "talent", "recruit", "hrbp",
                 "compensation", "benefits", "onboarding", "people ops", "hris",
                 "employee experience", "hr operations"]
TITLE_EXCLUDE = ["senior", "sr.", "lead", "head", "director", "vp", "manager",
                 "principal", "chief", "sign up", "talent community", "talent network",
                 "general application", "future opportunities"]

# Location must contain one of these...
GOOD_LOC = ["india", "mumbai", "apac", "asia", "anywhere", "worldwide", "global", "any location"]
# ...and a "Remote" location is rejected if it names one of these regions
BAD_REGION_RE = (r"\b(us|usa|u\.s\.|uk|canada|united states|united kingdom|europe|emea|latam|"
                 r"latin america|germany|france|ireland|spain|netherlands|poland|portugal|"
                 r"australia|new zealand|brazil|mexico|argentina|singapore|japan|north america|"
                 r"eu|cet|est|pst)\b")
BLOCK_HINTS = ["us only", "united states only", "must reside in the us", "eu only", "uk only",
               "work authorization in the us", "located in the united states", "based in the us",
               "us-based", "authorized to work in the united states", "must be located in the"]
JUNK_TERMS = {"com", "https", "http", "www", "gt", "lt", "li", "amp", "nbsp", "ul", "br", "div"}
# ------------------------------

def strip(h):
    h = html.unescape(h or "")            # greenhouse sends escaped HTML
    return html.unescape(re.sub("<[^>]+>", " ", h))

def get(url):
    r = requests.get(url, timeout=20)
    return r.json() if r.status_code == 200 else None

def greenhouse(s):
    d = get(f"https://boards-api.greenhouse.io/v1/boards/{s}/jobs?content=true")
    if d is None: return None
    return [dict(company=s, title=j["title"], location=j["location"]["name"],
                 url=j["absolute_url"], desc=strip(j.get("content"))) for j in d.get("jobs", [])]

def lever(s):
    d = get(f"https://api.lever.co/v0/postings/{s}?mode=json")
    if not isinstance(d, list): return None
    return [dict(company=s, title=j["text"], location=j["categories"].get("location", "") or "",
                 url=j["hostedUrl"], desc=j.get("descriptionPlain", "")) for j in d]

def ashby(s):
    d = get(f"https://api.ashbyhq.com/posting-api/job-board/{s}")
    if d is None: return None
    return [dict(company=s, title=j["title"], location=j.get("location", "") or "",
                 url=j["jobUrl"], desc=j.get("descriptionPlain", "")) for j in d.get("jobs", [])]

def location_ok(loc):
    l = loc.lower().strip()
    if "hybrid" in l and "remote" not in l: return False
    if any(g in l for g in GOOD_LOC): return True
    if "remote" in l or l == "":
        return not re.search(BAD_REGION_RE, l)
    return False                           # a named city like San Francisco or Austin

def relevant(j):
    t = j["title"].lower(); text = j["desc"].lower()
    if not any(k in t for k in TITLE_INCLUDE) or any(k in t for k in TITLE_EXCLUDE): return False
    if not location_ok(j["location"]): return False
    if any(b in text for b in BLOCK_HINTS): return False
    if any(int(x) >= 5 for x in re.findall(r"(\d+)\+?\s*(?:years|yrs)", text)): return False
    return True

cv = os.environ["CV_TEXT"]; cvl = cv.lower()
today = datetime.date.today().isoformat()
old = {j["url"]: j for j in json.load(open("jobs.json"))} if os.path.exists("jobs.json") else {}

jobs, found = [], {}
for s in CANDIDATES:
    for name, f in (("greenhouse", greenhouse), ("lever", lever), ("ashby", ashby)):
        try: res = f(s)
        except Exception: res = None
        if res is not None:
            found[s] = name; jobs += res; break
print("Working boards:", found)
jobs = [j for j in jobs if relevant(j)]

# score: share of the posting's top keywords that already appear in your CV
if jobs:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform([j["desc"] for j in jobs]); terms = vec.get_feature_names_out()
    for k, j in enumerate(jobs):
        row = X[k].toarray()[0]
        skip = JUNK_TERMS | set(re.findall(r"[a-z0-9]+", j["company"].lower()))
        top = [terms[i] for i in row.argsort()[::-1][:60]
               if not (set(terms[i].split()) & skip)][:30]
        have = [t for t in top if t in cvl]
        j["match"] = round(100 * len(have) / max(1, len(top)))
        j["missing"] = [t for t in top if t not in cvl][:6]
        j["first_seen"] = old.get(j["url"], {}).get("first_seen", today)
        j["desc"] = j["desc"][:4000]
    jobs.sort(key=lambda j: -j["match"])

json.dump(jobs, open("jobs.json", "w"))

rows = ""
for j in jobs:
    new = "NEW" if j["first_seen"] == today else ""
    rows += (f"<tr><td>{new}</td><td>{html.escape(j['company'])}</td><td>{html.escape(j['title'])}</td>"
             f"<td>{html.escape(j['location'])}</td><td>{j['match']}%</td>"
             f"<td>{html.escape(', '.join(j['missing']))}</td>"
             f"<td><a href='{html.escape(j['url'])}' target='_blank' rel='noopener'>Open posting</a></td></tr>")
os.makedirs("docs", exist_ok=True)
open("docs/index.html", "w").write(f"""<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>HR job matches</title>
<style>body{{font-family:system-ui;margin:20px}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ddd;padding:8px;text-align:left;font-size:14px;vertical-align:top}}
th{{background:#f5f5f5}}td:first-child{{color:#c00;font-weight:700}}</style>
<h2>Remote HR jobs matched to your CV</h2>
<p>Updated {today} &middot; {len(jobs)} roles &middot; Match = share of the posting's key terms already in your CV
(30-50% is good for a fresher). Always read the posting to confirm it hires from India.</p>
<table><tr><th></th><th>Company</th><th>Role</th><th>Location</th><th>Match</th>
<th>Key terms missing from CV</th><th>Link</th></tr>{rows}</table>""")
print(len(jobs), "jobs written")
