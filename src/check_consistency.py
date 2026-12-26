"""Đối chiếu đơn và lô trên toàn bộ tập test. Chạy từ thư mục dự án."""
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix
from inference import clean, valid, load_all, predict

if __name__ == '__main__':
    torch.set_num_threads(3)
    bundles = load_all()
    summary = []
    for key, file in [('toxic', 'processed/toxic'), ('spam', 'processed/spam'),
                      ('toxic_social', 'processed_social/toxic')]:
        if key not in bundles:
            continue
        df = pd.read_csv('data/'+file+'.csv').query("split=='test'")
        texts = [clean(s) for s in df.text]
        mask = np.asarray([valid(s) for s in texts])
        y = df.label.to_numpy()
        p = predict(bundles[key], texts, key)
        one = np.array([predict(bundles[key], [s], key)['verdict'][0] for s in texts])
        back = predict(bundles[key], texts[::-1], key, 37)['verdict'][::-1]
        print(key, 'n',len(y),'single vs batch',sum(p['verdict']!=one),'reverse',sum(back!=one),'excluded by UI',sum(~mask),flush=True)
        np.testing.assert_array_equal(one,p['verdict'])
        np.testing.assert_array_equal(one,back)
        for label, ix in [('full', np.ones(len(y), dtype=bool)),('ui',mask)]:
            for name in ['svm','net','verdict']:
                z = p[name][ix]
                tn,fp,fn,tp=confusion_matrix(y[ix],z,labels=[0,1]).ravel()
                summary.append(dict(source=key,subset=label,model=name,n=len(z),TN=tn,FP=fp,FN=fn,TP=tp,
                         macro_F1=f1_score(y[ix],z,average='macro')))
    result = pd.DataFrame(summary)
    print(result.to_string(index=False))
    result.to_csv("results/check_consistency.csv",index=False)
