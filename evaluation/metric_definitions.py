import numpy as np

def evaluate(gt,pred,mask,classes):
    mask=mask&np.isin(gt,classes);n=int(mask.sum());c=len(classes)
    cm=np.zeros((c,c+1),np.int64)
    if n:
        y=gt[mask];p=pred[mask]
        yi=np.full(n,-1,np.int64);pi=np.full(n,c,np.int64)
        for i,label in enumerate(classes):yi[y==label]=i;pi[p==label]=i
        assert (yi>=0).all()
        cm=np.bincount(yi*(c+1)+pi,minlength=c*(c+1)).reshape(c,c+1)
    return summarize(cm,classes)

def summarize(cm,classes):
    n=int(cm.sum());support=cm.sum(1);pred=cm[:,:len(classes)].sum(0);tp=np.diag(cm[:,:len(classes)])
    recall=np.divide(tp,support,out=np.zeros(len(classes),float),where=support>0)
    iou=np.divide(tp,support+pred-tp,out=np.zeros(len(classes),float),where=support+pred-tp>0)
    f1=np.divide(2*tp,support+pred,out=np.zeros(len(classes),float),where=support+pred>0)
    oa=float(tp.sum()/n) if n else None
    expected=float(np.dot(support.astype(float),pred.astype(float))/n**2) if n else None
    kappa=float((oa-expected)/(1-expected)) if n and expected<1 else None
    return dict(n=n,OA_percent=None if n==0 else oa*100,AA_percent=None if n==0 else float(recall.mean()*100),
        Kappa=kappa,mIoU_percent=None if n==0 else float(iou.mean()*100),Macro_F1=None if n==0 else float(f1.mean()),
        supported_classes=int((support>0).sum()),rejected_or_unrecognized=int(cm[:,-1].sum()),
        confusion_matrix=cm.tolist(),classes=classes,support=support.tolist(),PA_percent=(recall*100).tolist(),
        IoU_percent=(iou*100).tolist(),per_class_F1=f1.tolist(),
        supported_only_AA_percent=None if n==0 else float(recall[support>0].mean()*100),
        supported_only_mIoU_percent=None if n==0 else float(iou[support>0].mean()*100),
        supported_only_Macro_F1=None if n==0 else float(f1[support>0].mean()))
