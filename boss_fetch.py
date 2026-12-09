"""Fetch only N images from the BOSSbase 1.01 zip with HTTP range requests (server is very slow)."""
import io, os, struct, sys, zlib, subprocess
from concurrent.futures import ThreadPoolExecutor
U = "http://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip"
SIZE = 1671626159
N = int(sys.argv[1]); OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

def get(a, b):
    return subprocess.run(["curl", "-sfL", "--retry", "5", "-r", f"{a}-{b}", U], capture_output=True, check=True).stdout

cd = get(1670587147, SIZE - 1)
ents, i = [], 0
while cd[i:i + 4] == b"PK\x01\x02":
    meth, = struct.unpack("<H", cd[i + 10:i + 12])
    csize, usize, nl, el, cl = struct.unpack("<IIHHH", cd[i + 20:i + 34])
    off, = struct.unpack("<I", cd[i + 42:i + 46])
    name = cd[i + 46:i + 46 + nl].decode()
    if name.endswith(".pgm"):
        ents.append((name, meth, csize, off))
    i += 46 + nl + el + cl
ents.sort(key=lambda e: int(os.path.basename(e[0])[:-4]))
ents = ents[:N]
print(len(ents), "entries, avg compressed", sum(e[2] for e in ents) // len(ents), flush=True)

def job(e):
    name, meth, csize, off = e
    dst = os.path.join(OUT, os.path.basename(name))
    if os.path.exists(dst):
        return
    raw = get(off, off + 30 + 256 + csize)
    nl, el = struct.unpack("<HH", raw[26:30])
    data = raw[30 + nl + el:30 + nl + el + csize]
    if meth == 8:
        data = zlib.decompress(data, -15)
    open(dst + ".tmp", "wb").write(data); os.rename(dst + ".tmp", dst)

with ThreadPoolExecutor(8) as ex:
    for k, _ in enumerate(ex.map(job, ents), 1):
        if k % 100 == 0: print(k, flush=True)
print("done")
