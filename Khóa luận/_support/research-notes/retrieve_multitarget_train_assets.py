"""Retrieve selected original multi-target TRAIN images from public CODe ZIP by verified byte ranges."""
import csv, hashlib, io, json, pathlib, struct, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
ROOT=pathlib.Path.cwd()
SUPPORT=next(ROOT.glob('*/_support'))
DEST=SUPPORT/'dist/run22-assets'
DEST.mkdir(parents=True,exist_ok=True)
SOURCE='https://huggingface.co/datasets/zirak-ai/COde/resolve/main/COde-Dataset.zip'
audit=SUPPORT/'audit/code_review_v5/image_audit.csv'
checks=json.loads((audit.parent/'artifact_checksums.json').read_text(encoding='utf8'))
assert hashlib.sha256(audit.read_bytes()).hexdigest()==checks[audit.name]
with audit.open(encoding='utf-8-sig') as stream: index={r['path']:r['file_sha256'] for r in csv.DictReader(stream)}
prepared=ROOT/'Data/COde_processed/code_v1'
release=json.loads((prepared/'release.json').read_text(encoding='utf8'))
manifest=prepared/'student_multilabel_candidate_train.jsonl'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==release['file_checksums'][manifest.name]
rows=[r for r in map(json.loads,manifest.open(encoding='utf8')) if len(r['target_labels'])>1 and r['photo_paths']]
def selected(paths,n):
 paths=sorted(paths)
 return paths if len(paths)<=n else [paths[round(i*(len(paths)-1)/(n-1))] for i in range(n)]
names={p for r in rows for field,n in [('photo_paths',8),('radiograph_paths',2)] for p in selected(r[field],n)}
r=requests.get(SOURCE,headers={'Range':'bytes=-65536','Accept-Encoding':'identity'},timeout=30);r.raise_for_status()
assert r.status_code==206
size=int(r.headers['Content-Range'].split('/')[-1]);url=r.url
def fetch(start,end):
 for retry in range(4):
  try:
   with requests.get(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},timeout=90) as reply:
    if reply.status_code!=206 or reply.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
     raise IOError(f'Unexpected range response {reply.status_code}')
    data=reply.content
    if len(data)!=end-start+1:raise IOError('Truncated byte range')
    return data
  except (requests.RequestException,OSError) as exc:
   if retry==3:raise
   time.sleep(2**retry)
class Remote(io.RawIOBase):
 def __init__(self): self.pos=0
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,pos,whence=0):
  self.pos=pos if whence==0 else self.pos+pos if whence==1 else size+pos
  return self.pos
 def read(self,n=-1):
  n=min(n if n>=0 else size-self.pos,size-self.pos)
  if n<=0:return b''
  data=fetch(self.pos,self.pos+n-1);self.pos+=n
  return data
with zipfile.ZipFile(Remote()) as z:
 infos=sorted(z.infolist(),key=lambda x:x.header_offset)
 entries={info.filename[info.filename.index('Images/'):]:info for info in infos if 'Images/' in info.filename and not info.is_dir()}
 ends={info.filename:(infos[i+1].header_offset-1 if i+1<len(infos) else z.start_dir-1) for i,info in enumerate(infos)}
assert names<=entries.keys() and names<=index.keys()
missing=[]
for name in sorted(names):
 path=DEST/name
 if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==index[name]:continue
 info=entries[name];missing.append((info.header_offset,ends[info.filename],name,info))
missing.sort()
groups=[]
for entry in missing:
 start,end,*_=entry
 if groups and start-groups[-1][-1][1]<=131072 and end-groups[-1][0][0]<=8*1024*1024:
  groups[-1].append(entry)
 else:groups.append([entry])
print(f'{len(names)} selected train images, {len(missing)} missing, {len(groups)} ranges, {sum(g[-1][1]-g[0][0]+1 for g in groups)/1e6:.1f} MB',flush=True)
def extract(group):
 start,end=group[0][0],group[-1][1]
 data=fetch(start,end)
 for header,_,name,info in group:
  off=header-start
  if data[off:off+4]!=b'PK\x03\x04':raise ValueError('Invalid ZIP local header')
  fn,extra=struct.unpack_from('<HH',data,off+26)
  offset=off+30+fn+extra
  raw=data[offset:offset+info.compress_size]
  if info.compress_type==zipfile.ZIP_STORED:body=raw
  elif info.compress_type==zipfile.ZIP_DEFLATED:body=zlib.decompress(raw,-15)
  else:raise ValueError('Unsupported compression')
  if len(body)!=info.file_size or hashlib.sha256(body).hexdigest()!=index[name]:raise ValueError('Original image checksum mismatch')
  path=DEST/name
  path.parent.mkdir(parents=True,exist_ok=True)
  path.write_bytes(body)
 return len(group)
done=len(names)-len(missing)
with ThreadPoolExecutor(max_workers=12) as pool:
 for f in as_completed([pool.submit(extract,g) for g in groups]):
  done+=f.result()
  if done%100<10 or done==len(names):print(f'Verified {done}/{len(names)}',flush=True)
for name in names:assert hashlib.sha256((DEST/name).read_bytes()).hexdigest()==index[name]
(DEST/'image_index.json').write_text(json.dumps({'release_id':release['release_id'],'images':{n:index[n] for n in sorted(names)},
    'source':'official COde archive, exact historical audited file hashes; train multi-target only'},indent=2),encoding='utf8')
(DEST/'dataset-metadata.json').write_text(json.dumps({'title':'ClinDistill Multi Target Train Images V1',
    'id':'messi1231/clindistill-multi-target-train-images-v1','description':'Private train-only subset of https://huggingface.co/datasets/zirak-ai/COde, CC BY 4.0; historical SHA256 verified.','licenses':[{'name':'CC-BY-4.0'}]},indent=2),encoding='utf8')
print('COMPLETE: all selected photo and radiograph bytes independently verified.',flush=True)
