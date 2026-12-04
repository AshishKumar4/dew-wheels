"""Preserve an immutable object by digest; only a verified destination can be indexed."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request


def json_url(url,token,method='GET',body=None):
    req=urllib.request.Request(url,method=method,data=None if body is None else json.dumps(body).encode(),headers={'Authorization':'Bearer '+token,'User-Agent':'dew-wheel-index','Accept':'application/vnd.github+json'})
    with urllib.request.urlopen(req,timeout=60) as f:return json.load(f)


def release(repo,tag,auth,target=None):
    base='https://api.github.com/repos/'+repo
    try:return json_url(base+'/releases/tags/'+tag,auth)
    except urllib.error.HTTPError as error:
        if error.code!=404 or not target:raise
        return json_url(base+'/releases',auth,'POST',{'tag_name':tag,'target_commitish':target,'name':tag})


def upload(repo,rel,path,name,sha,size,auth):
    api=f"https://api.github.com/repos/{repo}/releases/{rel['id']}/assets"
    for page in range(1,102):
        assets=json_url(f'{api}?per_page=100&page={page}',auth)
        match=next((a for a in assets if a['name']==name),None)
        if match:
            if (match.get('digest'),match['size'])!=('sha256:'+sha,size):raise RuntimeError('existing different asset '+name)
            break
        if len(assets)<100:
            dest=urllib.parse.urlsplit(rel['upload_url'].split('{')[0]);conn=http.client.HTTPSConnection(dest.hostname,timeout=600)
            with path.open('rb') as src:
                conn.request('POST',dest.path+'?'+urllib.parse.urlencode({'name':name}),body=src,headers={'Authorization':'Bearer '+auth,'User-Agent':'dew-wheel-index','Content-Length':str(size),'Content-Type':'application/octet-stream'})
                ans=conn.getresponse();data=ans.read();conn.close()
            if ans.status!=201:raise RuntimeError(f'asset {name}: {ans.status} {data[:160]!r}')
            match=json.loads(data);break
    if not match or match.get('digest')!='sha256:'+sha:raise ValueError('missing or corrupt uploaded asset '+name)
    fetch=urllib.request.Request(match['browser_download_url'],headers={'User-Agent':'dew-wheel-migration/1'})
    with urllib.request.urlopen(fetch,timeout=180) as src:
        if hashlib.file_digest(src,'sha256').hexdigest()!=sha:raise ValueError('public bytes disagree for '+name)
    return match['browser_download_url']


def copy_one(row,auth,repo,tag,target):
    key=row['key'];name=Path(key).name;want=row['sha256'];size=row['bytes'];input_url=row.get('source','https://pypi.dewml.dev/'+urllib.parse.quote(key,safe='/'))
    if not re.fullmatch(r'[a-zA-Z0-9_.+-]+',name) or not re.fullmatch('[0-9a-f]{64}',want) or size<0:raise ValueError(key)
    if urllib.parse.urlsplit(input_url).hostname not in ('pypi.dewml.dev','github.com'):raise ValueError('untrusted release source')
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'source';h=hashlib.sha256();n=0
        fetch=urllib.request.Request(input_url,headers={'User-Agent':'dew-wheel-migration/1','Accept-Encoding':'identity'})
        with urllib.request.urlopen(fetch,timeout=180) as src,p.open('wb') as out:
            while block:=src.read(1048576):n+=len(block);h.update(block);out.write(block)
        if n!=size or h.hexdigest()!=want:raise ValueError('source verification failed for '+key)
        final=release(repo,tag,auth,target);ret=upload(repo,final,p,name,want,n,auth)
    print(key,n,want,ret,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('manifest',type=Path);parser.add_argument('group');args=parser.parse_args();manifest=json.loads(args.manifest.read_text());repo=os.environ['GITHUB_REPOSITORY'];auth=os.environ['GITHUB_TOKEN']
    rows=[r for r in manifest if r['group']==args.group]
    if not rows:raise SystemExit('no files in this group')
    for row in rows:copy_one(row,auth,repo,'archive-'+args.group,os.environ['GITHUB_SHA'])

if __name__=='__main__':main()
