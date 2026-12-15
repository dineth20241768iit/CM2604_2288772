# Group fairness metrics for the ethics audit.
import numpy as np
import pandas as pd


def group_report(y, pred, groups) -> pd.DataFrame:
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        yt, yp = y[m], pred[m]
        tp = ((yp == 1) & (yt == 1)).sum()
        fp = ((yp == 1) & (yt == 0)).sum()
        fn = ((yp == 0) & (yt == 1)).sum()
        tn = ((yp == 0) & (yt == 0)).sum()
        rows.append({"group": g, "n": int(m.sum()),
                     "base churn rate": yt.mean(),
                     "selection rate": yp.mean(),
                     "TPR (recall)": tp / max(tp + fn, 1),
                     "FPR": fp / max(fp + tn, 1),
                     "precision": tp / max(tp + fp, 1)})
    return pd.DataFrame(rows).set_index("group").round(3)
