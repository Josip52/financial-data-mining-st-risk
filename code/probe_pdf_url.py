"""Probe CNINFO PDF download URL - try different API patterns."""
import re
import json
import requests

s = requests.Session()
s.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "http://www.cninfo.com.cn/",
})

ann_id = "1204519141"
stock_code = "000002"
org_id = "gssz0000002"

# Print JS configuration from the detail page
print("=== JS config from detail page ===")
r = s.get(f"http://www.cninfo.com.cn/new/disclosure/detail?stockCode={stock_code}&announcementId={ann_id}&orgId={org_id}", timeout=30)
# Extract v3_cninfo config
v3_match = re.search(r'var v3_cninfo\s*=\s*(\{.*?\});', r.text, re.DOTALL)
if v3_match:
    print("v3_cninfo:", v3_match.group(1)[:500])
else:
    print("No v3_cninfo found")

# Look for API endpoint patterns
api_matches = re.findall(r'(?:var\s+\w+\s*=\s*")([^"]*pdf[^"]*)"', r.text, re.IGNORECASE)
print("API with 'pdf':", api_matches)

# Look for finalpage specifically
finalpage_vars = re.findall(r'var\s+(\w+)\s*=\s*"([^"]*finalpage[^"]*)"', r.text, re.IGNORECASE)
print("Finalpage vars:", finalpage_vars)

# Look for all URL-like variables
url_vars = re.findall(r'(?:var\s+)?(\w+)\s*=\s*"((?:http|https)[^"]*cninfo[^"]*)";', r.text)
for var_name, var_value in url_vars[:10]:
    print(f"  {var_name} = {var_value}")

# Try CNINFO API for announcement detail
print("\n=== CNINFO API: announcement detail ===")
api_url = f"http://api.cninfo.com.cn/api/announcement/detail?announcementId={ann_id}"
print(f"Trying: {api_url}")
try:
    r = s.get(api_url, timeout=30)
    print(f"Status: {r.status_code}, Content-Type: {r.headers.get('Content-Type','')}")
    print(f"Response: {r.text[:1000]}")
except Exception as e:
    print(f"Error: {e}")

# Try the data20 announcement endpoint
print("\n=== CNINFO data20 announcement ===")
data20_url = f"http://www.cninfo.com.cn/data20/announcement/detail?announcementId={ann_id}"
print(f"Trying: {data20_url}")
try:
    r = s.get(data20_url, headers={"X-Requested-With": "XMLHttpRequest", "Referer": "http://www.cninfo.com.cn/new/disclosure/detail"}, timeout=30)
    print(f"Status: {r.status_code}, Content-Type: {r.headers.get('Content-Type','')}")
    print(f"Response: {r.text[:1000]}")
except Exception as e:
    print(f"Error: {e}")

# Try a more recent ann_id
print("\n=== NEWER ANNOUNCEMENT TESTS ===")
new_ann_id = "1222974139"  # 2024 report
# Try download-v2
dl_urls = [
    f"http://www.cninfo.com.cn/new/disclosure/download?announcementId={new_ann_id}",
    f"http://www.cninfo.com.cn/new/disclosure/downLoad?announcementId={new_ann_id}",
    f"http://static.cninfo.com.cn/finalpage/{new_ann_id[:4]}/{new_ann_id}.PDF",
    f"http://static.cninfo.com.cn/finalpage/{new_ann_id[:6]}/{new_ann_id}.PDF",
]
for u in dl_urls:
    try:
        r = s.head(u, timeout=10, allow_redirects=True)
        print(f"  {u} -> {r.status_code} (CT: {r.headers.get('Content-Type','')}, CL: {r.headers.get('Content-Length','')})")
    except Exception as e:
        print(f"  {u} -> Error: {e}")
