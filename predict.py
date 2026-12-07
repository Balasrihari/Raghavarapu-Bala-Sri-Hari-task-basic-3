import argparse
from pathlib import Path
import cv2
from pipeline import Predictor, annotate

def main():
    p=argparse.ArgumentParser(description='Local image-only educational prediction')
    p.add_argument('--image',required=True)
    p.add_argument('--output',default='outputs/private_prediction.jpg')
    p.add_argument('--enhance',action='store_true')
    args=p.parse_args()
    image=cv2.imread(args.image)
    if image is None: raise ValueError('Image missing or unreadable')
    result=Predictor().predict(image,args.enhance)
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(output),annotate(image,result)): raise OSError('Unable to save output')
    print(result if result else 'No face detected')
    print('Saved local image:', output)

if __name__=='__main__': main()
