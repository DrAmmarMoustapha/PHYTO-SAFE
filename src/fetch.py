"""Refuse unannounced replacement snapshots."""
from pathlib import Path
import hashlib,json,urllib.request,shutil
def check(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 Path('data').mkdir(exist_ok=True)
 for r in json.load(open('audit/sources.json')):
  p=Path('data')/r['file']
  if not p.exists():
   tmp=p.with_suffix('.partial')
   with urllib.request.urlopen(r['url'],timeout=300) as f,tmp.open('wb') as out:shutil.copyfileobj(f,out)
   if check(tmp)!=r['sha256']:raise ValueError('Snapshot mismatch: '+str(p))
   tmp.replace(p)
  if check(p)!=r['sha256']:raise ValueError('Snapshot mismatch: '+str(p))
  print('Verified',p)
if __name__=='__main__':main()
