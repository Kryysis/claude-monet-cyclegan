import argparse
from pathlib import Path
from collections import Counter
from PIL import Image
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset import IMAGE_EXTENSIONS

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-root',type=Path,default=Path('dataset')); a=p.parse_args()
    for domain in ('monet','photo'):
        folder=a.data_root/domain
        if not folder.is_dir(): raise FileNotFoundError(folder)
        files=sorted(x for x in folder.iterdir() if x.suffix.lower() in IMAGE_EXTENSIONS)
        sizes=Counter()
        for f in files:
            with Image.open(f) as im:
                im.verify()
            with Image.open(f) as im: sizes[im.size]+=1
        print(f'{domain}: {len(files)} images; dimensions: {dict(sizes)}')
        if len(files)==0: raise RuntimeError(f'No images in {folder}')
        if sizes != {(256,256):len(files)}:
            raise ValueError(f'{domain} images must all be 256x256 for strict training; found {dict(sizes)}')
    print('Dataset audit: PASS')
if __name__=='__main__': main()
