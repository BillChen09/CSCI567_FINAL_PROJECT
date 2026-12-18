"""Offline, validated RN50 input pipeline for the three CoOp data sets."""
import gzip
import hashlib
import json
import re
import shutil
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torch.nn.functional import normalize

ROOT = Path(__file__).resolve().parent
SOURCES = (ROOT/'downloads', ROOT, Path.home()/'Downloads', Path.home()/'.cache'/'clip')
RN = 'afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762'
BPE = 'bpe_simple_vocab_16e6.txt.gz'
SPECS = {
    'dtd': ('DescribableTextures',47,'dtd-r1.0.1.tar.gz','fff73e5086ae6bdbea199a49dfb8a4c1',
            'images','a photo of a {} texture.'),
    'pets': ('OxfordPets',37,'images.tar.gz','5c4f3ee8e5d25df40f4fd59a7f44e54c',
             'images','a photo of a {}, a type of pet.'),
    'caltech': ('Caltech101',100,'101_ObjectCategories.tar.gz','b224c7392d521a49829488ab0f1120d9',
                '101_ObjectCategories','a photo of a {}.'),
}
preprocess = transforms.Compose([
    transforms.Resize(224,interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),transforms.ToTensor(),
    transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])


def digest(p,algo='sha256'):
    h=hashlib.new(algo)
    with p.open('rb') as f:
        for part in iter(lambda:f.read(4194304),b''):
            h.update(part)
    return h.hexdigest()


def locate(name):
    for src in SOURCES:
        if (src/name).is_file():
            return src/name
    return None


def inventory(ds):
    name,_,archive,*_=SPECS[ds]
    required=['RN50.pt','split_zhou_'+name+'.json',archive]
    if not locate(BPE):
        required.append('CLIP-main.zip')
    return [x for x in required if not locate(x)]


def vocabulary():
    raw=locate(BPE)
    if raw:
        return raw.read_bytes()
    with zipfile.ZipFile(locate('CLIP-main.zip')) as z:
        info=next(i for i in z.infolist() if i.filename.endswith('/clip/'+BPE))
        if info.file_size>3000000:
            raise ValueError('Unexpected vocabulary size')
        return z.read(info)


def tokens(prompts,blob):
    # OpenAI CLIP byte BPE restricted to the ASCII prompts used in this study.
    merges=[tuple(row.split()) for row in gzip.decompress(blob).decode().splitlines()[1:48895]]
    assert len(merges)==48894
    rank={p:i for i,p in enumerate(merges)}
    chars=[chr(i) for i in (*range(33,127),*range(161,173),*range(174,256))]
    chars.extend(chr(256+i) for i in range(256-len(chars)))
    vocab=chars+[c+'</w>' for c in chars]+[''.join(p) for p in merges]
    enc={s:i for i,s in enumerate(vocab)}
    assert len(enc)==49406
    result=torch.zeros(len(prompts),77,dtype=torch.long)
    for i,text in enumerate(prompts):
        if not text.isascii():
            raise ValueError(text)
        ids=[49406]
        for part in re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",text.lower()):
            pieces=list(part)
            pieces[-1]+='</w>'
            while len(pieces)>1:
                pair=min(zip(pieces,pieces[1:]),key=lambda p:rank.get(p,10**9))
                if pair not in rank:
                    break
                out=[]
                j=0
                while j<len(pieces):
                    if tuple(pieces[j:j+2])==pair:
                        out.append(''.join(pair))
                        j+=2
                    else:
                        out.append(pieces[j])
                        j+=1
                pieces=out
            ids.extend(enc[a] for a in pieces)
        ids.append(49407)
        result[i,:len(ids)]=torch.tensor(ids)
    return result


def unpack(ds,archive):
    _,_,_,expected,sub,_=SPECS[ds]
    root=ROOT/'data'/ds
    flag=root/'.verified'
    if flag.exists() and flag.read_text()==expected:
        return root
    if digest(archive,'md5')!=expected:
        raise ValueError(f'{archive.name} does not match torchvision MD5 {expected}')
    print('Extracting',archive,flush=True)
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            if not member.isfile() or not member.name.lower().endswith(('.jpg','.jpeg','.png')):
                continue
            parts=PurePosixPath(member.name).parts
            if sub not in parts:
                continue
            rel=parts[parts.index(sub)+1:]
            if not rel or any(x.startswith('.') or ':' in x or '\\' in x for x in rel):
                continue
            target=root.joinpath(*rel)
            if root.resolve() not in target.resolve().parents:
                raise ValueError(member.name)
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src, target.open('wb') as dst:
                shutil.copyfileobj(src,dst)
    flag.write_text(expected)
    return root


def read_split(ds,root,split):
    _,n,_,_,sub,prompt=SPECS[ds]
    groups=json.loads(split.read_text(encoding='utf-8-sig'))
    paths=set()
    names={}
    data=[]
    for key in ['train','val','test']:
        images,labels=[],[]
        for file,c,name in groups[key]:
            parts=PurePosixPath(file.replace('\\','/')).parts
            if sub in parts:
                parts=parts[parts.index(sub)+1:]
            if any(p in ('.','..') or ':' in p for p in parts):
                raise ValueError(file)
            p=root.joinpath(*parts)
            if not p.is_file() or p in paths or root.resolve() not in p.resolve().parents:
                raise ValueError(f'Missing, repeated or invalid sample {p}')
            paths.add(p)
            if names.setdefault(c,name)!=name:
                raise ValueError('Label mismatch')
            images.append(p)
            labels.append(c)
        if set(labels)!=set(range(n)):
            raise ValueError('Wrong class count')
        data.append((images,torch.tensor(labels,dtype=torch.long)))
    return data,[prompt.format(names[i].replace('_',' ')) for i in range(n)]


class Images(torch.utils.data.Dataset):
    def __init__(self,paths):
        self.paths=paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self,i):
        with Image.open(self.paths[i]) as img:
            return preprocess(img.convert('RGB'))


@torch.inference_mode()
def extract(ds,workers=2):
    name,n,archive,md5,_,prompt=SPECS[ds]
    split=locate('split_zhou_'+name+'.json')
    path=locate('RN50.pt')
    blob=vocabulary()
    key=hashlib.sha256((RN+digest(split)+md5+prompt+hashlib.sha256(blob).hexdigest()+
                        digest(Path(__file__))).encode()).hexdigest()
    cache=ROOT/'features'/ds/key
    cache.mkdir(parents=True,exist_ok=True)
    files=[cache/(k+'.npz') for k in ('train','val','test')]
    if not all(f.exists() for f in files):
        if digest(path)!=RN:
            raise ValueError('Incorrect RN50.pt SHA-256')
        data,prompts=read_split(ds,unpack(ds,locate(archive)),split)
        print('Loaded split',ds,[len(g[0]) for g in data])
        (cache/'prompts.json').write_text(json.dumps(prompts,indent=2))
        shutil.copyfile(split,cache/'split.json')
        model=torch.jit.load(str(path),map_location='cuda:0').eval()
        tok=tokens(prompts+['a photo of a cat.'],blob)
        assert tok[-1,:8].tolist()==[49406,320,1125,539,320,2368,269,49407]
        w=normalize(model.encode_text(tok[:-1].cuda()).float())
        assert w.shape==(n,1024)
        for file,(paths,y) in zip(files,data):
            if file.exists():
                continue
            loader=torch.utils.data.DataLoader(Images(paths),batch_size=64,num_workers=workers,
                                                shuffle=False,pin_memory=True)
            chunks=[]
            for i,x in enumerate(loader):
                z=model.encode_image(x.cuda(non_blocking=True).half())
                chunks.append(normalize(z.float()).cpu())
                if (i+1)%10==0 or i+1==len(loader):
                    print(ds,file.stem,i+1,'/',len(loader),flush=True)
            tmp=file.with_suffix('.partial')
            with tmp.open('wb') as out:
                np.savez(out,x=torch.cat(chunks).numpy(),y=y.numpy(),w=w.cpu().numpy())
            tmp.replace(file)
        del model
    out=[]
    for file in files:
        with np.load(file,allow_pickle=False) as pack:
            x,y,w=[torch.from_numpy(pack[k]).cuda() for k in ('x','y','w')]
        assert x.shape==(len(y),1024) and w.shape==(n,1024)
        for matrix in [x,w]:
            torch.testing.assert_close(matrix.norm(dim=1),torch.ones(len(matrix),device='cuda'),
                                       atol=1e-5,rtol=1e-5)
        out.extend([x,y])
    return tuple(out+[w]),key
