"""Local educational inference. No identity recognition or image uploads."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
AGE = ['0-2','4-6','8-13','15-20','25-32','38-43','48-53','60+']
GENDER = ['Male','Female']  # model's binary appearance labels, not identity
MEAN = (78.4263377603, 87.7689143744, 114.895847746)


def enhance(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
    return cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)


def variants(image, box=None):
    """Deterministic challenges; occlusion anchored to a detected face."""
    yield 'original', image.copy()
    yield 'low_light', np.clip(image.astype(float)*.45,0,255).astype('uint8')
    yield 'bright_light', np.clip(image.astype(float)*1.55+20,0,255).astype('uint8')
    if box is not None:
        x,y,w,h = box
        occluded = image.copy()
        occluded[y+h//2:y+h, x:x+w] = 100
        yield 'partial_occlusion', occluded


class FaceDetector:
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
        if self.cascade.empty():
            raise RuntimeError('Could not load OpenCV face cascade')

    def boxes(self, image, improve=False):
        source = enhance(image) if improve else image
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40,40))
        return sorted([tuple(map(int,b)) for b in boxes],key=lambda b:b[2]*b[3],reverse=True)


class Predictor:
    def __init__(self, model_dir=ROOT/'models', threshold=.55):
        self.detector = FaceDetector()
        self.threshold = threshold
        paths = [Path(model_dir)/p for p in ['age_deploy.prototxt','age_net.caffemodel','gender_deploy.prototxt','gender_net.caffemodel']]
        if not all(p.is_file() for p in paths):
            raise FileNotFoundError('Missing model files. Run python download_models.py or see README.')
        self.age = cv2.dnn.readNetFromCaffe(str(paths[0]),str(paths[1]))
        self.gender = cv2.dnn.readNetFromCaffe(str(paths[2]),str(paths[3]))

    def classify(self, net, face, labels):
        blob = cv2.dnn.blobFromImage(face,1.0,(227,227),MEAN,swapRB=False,crop=False)
        net.setInput(blob)
        scores = net.forward().ravel()
        if len(scores)!=len(labels) or not np.isfinite(scores).all():
            raise ValueError('Unexpected classifier output')
        i = int(np.argmax(scores))
        score = float(scores[i])
        return (labels[i] if score>=self.threshold else 'Uncertain'), score

    def predict(self, image, improve=False):
        result=[]
        for x,y,w,h in self.detector.boxes(image,improve):
            p=round(.10*max(w,h))
            face=image[max(0,y-p):min(image.shape[0],y+h+p),max(0,x-p):min(image.shape[1],x+w+p)]
            if face.size==0: continue
            if improve: face=enhance(face)
            age, a=self.classify(self.age,face,AGE)
            gender, g=self.classify(self.gender,face,GENDER)
            result.append(dict(box=(x,y,w,h),age=age,age_score=a,gender_label=gender,gender_score=g))
        return result


def annotate(image, results):
    canvas=image.copy()
    for r in results:
        x,y,w,h=r['box']
        cv2.rectangle(canvas,(x,y),(x+w,y+h),(40,180,60),2)
        label=f"Age: {r['age']} | Model label: {r['gender_label']}"
        cv2.putText(canvas,label,(x,max(18,y-6)),cv2.FONT_HERSHEY_SIMPLEX,.48,(40,180,60),1,cv2.LINE_AA)
    if not results:
        cv2.putText(canvas,'No face detected',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
    return canvas
