import hashlib, json, os, sys, urllib.request, zipfile

d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external", "zenodo_7371624")
z = os.path.join(d, "models.zip")
meta = json.load(urllib.request.urlopen("https://zenodo.org/api/records/7371624"))
expected = meta["files"][0]["checksum"]
h = hashlib.md5()
with open(z, "rb") as f:
    while b := f.read(1 << 22):
        h.update(b)
print("zenodo:", expected, "local: md5:" + h.hexdigest())
if expected.split(":")[1] != h.hexdigest():
    sys.exit("CHECKSUM MISMATCH")
with zipfile.ZipFile(z) as zf:
    names = zf.namelist()
    bad = [n for n in names if n.startswith("/") or ".." in n.split("/")]
    if bad:
        sys.exit(f"unsafe paths: {bad}")
    print(len(names), "entries; first:", names[:20])
    print("testzip:", zf.testzip())
    zf.extractall(d)
print("extracted")
