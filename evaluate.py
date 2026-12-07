"""Evaluate on independent, consented, single-adult-face images; no photos in reports."""
from pathlib import Path
import hashlib
import json
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from pipeline import ROOT, AGE, GENDER, Predictor, variants


def clean_manifest(path):
    path=Path(path)
    df=pd.read_csv(path, dtype=str).fillna('')
    required=['image','age_group','gender_label']
    if not set(required).issubset(df.columns): raise ValueError(f'Expected columns: {required}')
    rows=[]; rejected=[]; hashes={}
    for i,r in df.iterrows():
        file=(path.parent/r.image).resolve()
        reason=''
        if not r.image or not file.is_file(): reason='missing file'
        elif r.age_group not in AGE: reason='invalid age group'
        elif r.gender_label not in GENDER+['']: reason='invalid optional label'
        else:
            im=cv2.imread(str(file))
            if im is None: reason='unreadable image'
            elif min(im.shape[:2])<40: reason='image too small'
            else:
                digest=hashlib.sha256(file.read_bytes()).hexdigest()
                if digest in hashes:
                    if hashes[digest]!=(r.age_group,r.gender_label):
                        raise ValueError(f'Conflicting labels on duplicate image at row {i+2}')
                    reason='duplicate image'
                else: hashes[digest]=(r.age_group,r.gender_label)
        if reason: rejected.append({'row':i+2,'reason':reason})
        else: rows.append({'sample':len(rows)+1,'file':str(file),'age_group':r.age_group,'gender_label':r.gender_label})
    return pd.DataFrame(rows,columns=['sample','file','age_group','gender_label']),pd.DataFrame(rejected,columns=['row','reason'])


def summarize(results):
    out=[]
    for (condition, method),g in results.groupby(['condition','method'],sort=False):
        detected=g.detected.astype(bool)
        # Accuracy includes missed faces and abstentions as wrong; optional label rows omitted.
        labeled=g.true_gender!=''
        out.append(dict(condition=condition,method=method,n=len(g),detection_rate=detected.mean(),
                        age_accuracy=(g.true_age==g.pred_age).mean(),
                        gender_labeled_n=int(labeled.sum()),
                        gender_label_accuracy=(g.loc[labeled,'true_gender']==g.loc[labeled,'pred_gender']).mean() if labeled.any() else np.nan,
                        age_coverage=(detected & (g.pred_age!='Uncertain')).mean()))
    return pd.DataFrame(out)


def charts(results, summary, out):
    sns.set_theme(style='whitegrid')
    for metric,title in [('detection_rate','Face detection rate'),('age_accuracy','End-to-end age-group accuracy'),('gender_label_accuracy','Agreement with optional binary labels')]:
        fig,ax=plt.subplots(figsize=(9,4.6))
        if summary[metric].notna().any():
            sns.barplot(data=summary,x='condition',y=metric,hue='method',ax=ax)
            ax.legend(title='Processing')
        else: ax.text(.5,.5,'No optional labels available',ha='center',va='center',transform=ax.transAxes)
        ax.set(title=title,ylim=(0,1),xlabel='',ylabel='Fraction'); ax.tick_params(axis='x',rotation=15)
        fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=150); plt.close(fig)
    orig=results[(results.condition=='original') & (results.method=='enhanced')]
    for field,labels in [('age',AGE),('gender',GENDER)]:
        valid=orig[orig[f'true_{field}']!='']
        if valid.empty: continue
        classes=labels+['Uncertain','No face']
        cm=confusion_matrix(valid[f'true_{field}'],valid[f'pred_{field}'],labels=classes)[:len(labels),:]
        fig,ax=plt.subplots(figsize=(10,6)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=classes,yticklabels=labels,ax=ax)
        ax.set(title=f'{field.title()} confusion matrix: original, enhanced',xlabel='Prediction',ylabel='Reference label')
        fig.tight_layout(); fig.savefig(out/f'{field}_confusion.png',dpi=150); plt.close(fig)


def run(manifest=ROOT/'data/manifest.csv', out=ROOT/'outputs'):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    clean,rejected=clean_manifest(manifest)
    rejected.to_csv(out/'cleaning_log.csv',index=False)
    if clean.empty: raise ValueError('No valid labeled images. Add consented images and manifest rows first.')
    predictor=Predictor(); records=[]; occlusion_skipped=0
    for r in clean.itertuples(index=False):
        image=cv2.imread(r.file)
        boxes=predictor.detector.boxes(image,True)
        if not boxes: occlusion_skipped+=1
        for condition,variant in variants(image,boxes[0] if boxes else None):
            for method in ['baseline','enhanced']:
                pred=predictor.predict(variant,method=='enhanced')
                # Single-person input; multiple faces treated as failure rather than silently selecting one.
                chosen=pred[0] if len(pred)==1 else None
                records.append(dict(sample=r.sample,condition=condition,method=method,detected=chosen is not None,face_count=len(pred),true_age=r.age_group,true_gender=r.gender_label,pred_age=chosen['age'] if chosen else 'No face',pred_gender=chosen['gender_label'] if chosen else 'No face',age_score=chosen['age_score'] if chosen else np.nan,gender_score=chosen['gender_score'] if chosen else np.nan))
    results=pd.DataFrame(records); summary=summarize(results)
    results.to_csv(out/'predictions_private.csv',index=False); summary.to_csv(out/'condition_summary.csv',index=False)
    charts(results,summary,out)
    metadata=dict(valid_images=len(clean),rejected_rows=len(rejected),occlusion_skipped=occlusion_skipped,notes='Occlusion results are conditional on an enhanced original face detection; compare sample counts. Scores are uncalibrated. Repeated variants are not independent subjects.')
    (out/'evaluation_notes.json').write_text(json.dumps(metadata,indent=2))
    lines=['# Evaluation insights','',f"Valid images: {len(clean)}; rejected rows: {len(rejected)}.",f'Images without a detected original face, excluded from occlusion test: {occlusion_skipped}.','']
    for r in summary.itertuples(index=False):
        lines.append(f'- {r.condition}, {r.method}: face detection {r.detection_rate:.1%}, age-group accuracy {r.age_accuracy:.1%} (n={r.n}).')
    lines+=['','These are descriptive sample results, not general population accuracy. Binary model labels are not gender identity.']
    (out/'insights.md').write_text('\n'.join(lines))
    return results,summary

if __name__=='__main__':
    _,summary=run(); print(summary.to_string(index=False))
