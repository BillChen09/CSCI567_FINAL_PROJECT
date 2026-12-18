"""Validate local ProKeR inputs and run all 75 paired settings. No network required."""
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
DOWNLOADS = ROOT / 'downloads'


def log(*values):
    text = ' '.join(map(str, values))
    print(text, flush=True)
    with (ROOT / 'start567.log').open('a', encoding='utf-8') as f:
        print(text, file=f)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def take_inner_archive(path, expected, digest):
    if path.exists():
        return
    candidates = list(DOWNLOADS.rglob(path.name))
    if len(candidates) == 1:
        require(digest(candidates[0], 'md5') == expected, 'Corrupt ' + str(candidates[0]))
        with candidates[0].open('rb') as src, path.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        return
    outer = DOWNLOADS / 'caltech-101.zip'
    require(outer.is_file(), 'Missing ' + str(path) + ' or caltech-101.zip')
    with zipfile.ZipFile(outer) as z, tempfile.TemporaryDirectory(dir=DOWNLOADS) as temp:
        matches = [i for i in z.infolist() if Path(i.filename).name == path.name]
        require(len(matches) == 1 and matches[0].file_size < 200_000_000, 'Unexpected Caltech ZIP content')
        staged = Path(temp) / path.name
        with z.open(matches[0]) as src, staged.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        require(digest(staged, 'md5') == expected, 'Caltech archive MD5 mismatch')
        staged.rename(path)
    log('Extracted', path.name)


def validate(inputs):
    # Keep input discovery restricted to this project's downloads folder.
    inputs.SOURCES = (DOWNLOADS,)
    failures = []
    def check(label, action):
        try:
            action()
            log('OK',label)
        except Exception as err:
            log('FAIL',label,err)
            failures.append(label)

    def model():
        require(inputs.digest(DOWNLOADS/'RN50.pt') == inputs.RN, 'SHA256 mismatch')
    def vocab():
        tok = inputs.tokens(['a photo of a cat.'], inputs.vocabulary())
        require(tok[0,:8].tolist() == [49406,320,1125,539,320,2368,269,49407], 'BPE mismatch')
    check('RN50.pt', model)
    check('CLIP-main.zip or BPE', vocab)
    for ds,(title,n,archive,md5,sub,prompt) in inputs.SPECS.items():
        path = DOWNLOADS / archive
        split = DOWNLOADS / ('split_zhou_' + title + '.json')
        def image_archive():
            if ds == 'caltech':
                take_inner_archive(path, md5, inputs.digest)
            require(inputs.digest(path,'md5') == md5, 'MD5 mismatch')
        def split_check():
            obj = json.loads(split.read_text(encoding='utf-8-sig'))
            seen = set()
            for key,minimum in [('train',16),('val',4),('test',1)]:
                counts = collections.Counter()
                for filename, label, name in obj[key]:
                    require(filename not in seen, 'Repeated image ' + filename)
                    seen.add(filename)
                    counts[label] += 1
                require(set(counts) == set(range(n)) and min(counts.values()) >= minimum,
                        'Unexpected labels or insufficient examples in ' + key)
        check(archive,image_archive)
        check(split.name,split_check)
    require(not failures, 'Cannot start. Check: ' + ', '.join(failures))
    for ds,(title,n,archive,md5,sub,prompt) in inputs.SPECS.items():
        root = inputs.unpack(ds, DOWNLOADS/archive)
        data,prompts = inputs.read_split(ds,root,DOWNLOADS/('split_zhou_'+title+'.json'))
        inputs.tokens(prompts,inputs.vocabulary())
        log(ds,'train/val/test', [len(x[0]) for x in data])
    log('PASS: 8/8 inputs and all split image paths')


def main():
    require(ROOT.is_dir() and DOWNLOADS.is_dir(), 'Missing project or downloads folder: ' + str(ROOT))
    os.chdir(ROOT)
    sys.path.insert(0,str(ROOT))
    log('Checking',DOWNLOADS,'with',sys.executable)
    import inputs
    import experiment
    import torch
    validate(inputs)
    if '--check' in sys.argv:
        return
    require(torch.cuda.is_available(),'CUDA unavailable. Use the Pytorch environment.')
    log('GPU',torch.cuda.get_device_name(0))
    results = ROOT/'results'
    for ds in inputs.SPECS:
        log('Starting',ds)
        data,key = inputs.extract(ds,workers=2)
        experiment.run(ds,data,results,key+inputs.digest(ROOT/'experiment.py'))
        del data
        torch.cuda.empty_cache()
        log('Finished',ds)
    summary = experiment.aggregate(results)
    require(len(summary)==120 and all(r['n']==5 for r in summary),'Incomplete results')
    log('COMPLETE: 75 settings, 600 method scores.',results/'summary.csv')
    if (ROOT/'report.py').is_file():
        try:
            from report import report
            report(results)
            log('Report:',results/'report.md')
        except Exception:
            log('Plot generation failed after CSV export:',traceback.format_exc())
    if os.name=='nt':
        import winsound
        winsound.MessageBeep()


if __name__=='__main__':
    try:
        main()
        if sys.stdin is not None and sys.stdin.isatty() and '--check' not in sys.argv:
            input("Completed. Press Enter to close.")
    except Exception:
        if ROOT.is_dir():
            log(traceback.format_exc())
        else:
            traceback.print_exc()
        if sys.stdin is not None and sys.stdin.isatty():
            input("Stopped. Press Enter to close.")
        sys.exit(1)
