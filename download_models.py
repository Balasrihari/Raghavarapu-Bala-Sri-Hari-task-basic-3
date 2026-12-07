"""Fetch model files from the listed research-code mirror; review source terms first."""
from pathlib import Path
from urllib.request import urlopen, Request
import shutil
import hashlib
import cv2

ROOT=Path(__file__).resolve().parent/'models'
BASE='https://raw.githubusercontent.com/Dev-AdityaPathania/face-age-gender-detection/main/'
FILES=['age_deploy.prototxt','age_net.caffemodel','gender_deploy.prototxt','gender_net.caffemodel']

def main():
    ROOT.mkdir(exist_ok=True)
    for name in FILES:
        dest=ROOT/name
        if not dest.exists():
            tmp=dest.with_suffix(dest.suffix+'.part')
            try:
                with urlopen(Request(BASE+name,headers={'User-Agent':'EducationalProject/1.0'}),timeout=90) as response, tmp.open('wb') as f:
                    shutil.copyfileobj(response,f)
                if tmp.stat().st_size < (1_000_000 if name.endswith('caffemodel') else 100):
                    raise ValueError('Download unexpectedly small')
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        print(name, 'SHA256:',hashlib.sha256(dest.read_bytes()).hexdigest())
    for model in ['age','gender']:
        cv2.dnn.readNetFromCaffe(str(ROOT/f'{model}_deploy.prototxt'),str(ROOT/f'{model}_net.caffemodel'))
    print('Model files loaded. Inference validation still required.')

if __name__=='__main__':
    main()
