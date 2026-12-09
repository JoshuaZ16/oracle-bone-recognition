"""Fetch pinned CUDA wheels from the official PyTorch index with SHA256 checks."""
import concurrent.futures
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
import urllib.parse
import urllib.request
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':self.links.extend([v for k,v in attrs if k=='href'])

base='https://download.pytorch.org/whl/cu126/'
requirements=[('torch','2.8.0+cu126'),('torchvision','0.23.0+cu126')]
metadata=Path('/opt/torch-cu126.metadata').read_text()
requirements.extend(re.findall(r'Requires-Dist: ([a-z0-9-]+)==([0-9.]+)',metadata))
tags=set(sys_tags())

def resolve(item):
    name,version=item
    url=base+name+'/'
    parser=Links();parser.feed(urllib.request.urlopen(url,timeout=60).read().decode())
    for link in parser.links:
        full=urllib.parse.urljoin(url,link)
        filename=urllib.parse.unquote(urllib.parse.urlparse(full).path.rsplit('/',1)[-1])
        try:dist,v,build,whltags=parse_wheel_filename(filename)
        except Exception:continue
        if str(v)==version and tags.intersection(whltags):
            digest=urllib.parse.parse_qs(urllib.parse.urlparse(full).fragment)['sha256'][0]
            return (full.split('#')[0],filename,digest)
    raise RuntimeError('No wheel '+str(item))

out=Path('/opt/obc-wheels');out.mkdir(exist_ok=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool: wheels=list(pool.map(resolve,requirements))
lines=[]
for url,name,digest in wheels:
    path=out/name
    if path.exists() and not Path(str(path)+'.aria2').exists() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:continue
    lines.extend([url,'  out='+name,'  checksum=sha-256='+digest])
inputs=out/'downloads.txt';inputs.write_text('\n'.join(lines)+'\n')
if lines:
    subprocess.run(['aria2c','--dir='+str(out),'--input-file='+str(inputs),'-x','8','-s','8','-j','4','-k','1M','--file-allocation=none','--summary-interval=30','--auto-file-renaming=false','--continue=true','--max-tries=3'],check=True)
for url,name,digest in wheels:assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest,name
(out/'VERIFIED').write_text('All official wheel SHA256 hashes match\n')
print('CUDA_WHEELS_VERIFIED',flush=True)
