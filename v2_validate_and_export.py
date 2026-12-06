"""PathWise V2: reproducible held-out evaluation and frozen-model export.

Run in MODEL repository after installing numpy pandas scikit-learn:
    python v2_validate_and_export.py

Consumes the original SYNTHETIC 300-row dataset, same V1 split / scaler / k=3.
V2 retains V1 assignments but adds a training-calibrated *atypical input*
validation guard (95th percentile of nearest-centroid Euclidean distance).
It is NOT a safety probability, real-world risk score, or evidence of improved
route safety. Outputs are JSON suitable for an inference-only Flask backend.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent
FEATURES=["night_crimes_per_month", "streetlights_per_100m", "night_foot_traffic_per_hr", "open_businesses_night", "dist_to_subway_m"]


def nearest_distances(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.sqrt(((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).min(axis=1))


def main():
    df=pd.read_csv(HERE/'street_segments.csv')
    assert len(df)==300 and df['segment_id'].is_unique
    train,test=train_test_split(df,test_size=0.30,random_state=42)
    scaler=StandardScaler().fit(train[FEATURES])
    xt=scaler.transform(train[FEATURES]);xh=scaler.transform(test[FEATURES])
    baseline=KMeans(n_clusters=1,n_init=10,random_state=42).fit(xt)
    v1=KMeans(n_clusters=3,n_init=10,random_state=42).fit(xt)

    # Only training data calibrates this additional validation feature.
    threshold=float(np.quantile(nearest_distances(xt,v1.cluster_centers_),0.95))
    atypical=nearest_distances(xh,v1.cluster_centers_)>threshold
    pred=v1.predict(xh)
    train_clusters=v1.labels_
    incident_means={i:float(train.loc[train_clusters==i,'night_crimes_per_month'].mean()) for i in range(3)}
    high=max(incident_means,key=incident_means.get)

    # The group naming mirrors PathWise V1. Check for changes before export.
    centers_unscaled=scaler.inverse_transform(v1.cluster_centers_)
    order=np.argsort(centers_unscaled[:,0])
    names={int(order[0]):'Quiet residential',int(order[1]):'Busy & bright',int(order[2]):'Dark & high-risk'}
    if centers_unscaled[order[0],2]>centers_unscaled[order[1],2]:
        names[int(order[0])],names[int(order[1])]=names[int(order[1])],names[int(order[0])]
    assert names[high]=='Dark & high-risk', 'Inspect cluster naming if model changes'
    actions={str(i):('AVOID at night' if i==high else 'OK to route') for i in range(3)}
    base_test_inertia=float(-baseline.score(xh))
    test_inertia=float(-v1.score(xh))
    test_silhouette=float(silhouette_score(xh,pred))

    # Assumed, not real, exposure proxy; same denominator & heldout rows.
    baseline_mean=float(test['night_crimes_per_month'].mean())
    allowed=test.loc[pred!=high,'night_crimes_per_month']
    v1_mean=float(allowed.mean())
    expected_factor=(10_000*8)/20_000 # entirely assumed per original V1 repo

    artifact={
       'schema_version':2,
       'model_version':'v2-validation-guard',
       'source_repo':'https://github.com/gracebaik/pathwise-model',
       'source_data':'street_segments.csv (SYNTHETIC, 300 rows)',
       'model':'KMeans',
       'n_clusters':3,
       'feature_order':FEATURES,
       'scaler_mean':scaler.mean_.tolist(),
       'scaler_scale':scaler.scale_.tolist(),
       'centroids_scaled':v1.cluster_centers_.tolist(),
       'cluster_names':{str(k):v for k,v in names.items()},
       'decision_by_cluster':actions,
       'validation':{'type':'nearest_centroid_distance',
                     'training_quantile':0.95,
                     'distance_threshold':threshold,
                     'units':'Euclidean distance in standardized five-feature space',
                     'meaning':'Unusual relative to simulated TRAINING data; NOT a safety confidence score'},
    }
    metrics={
       'source':'300 synthetic segments; no measured NYC outcomes',
       'split':'train_test_split(test_size=0.30,random_state=42)',
       'train_rows':int(len(train)),'heldout_rows':int(len(test)),
       'baseline':'k=1 single-cluster assignment; no avoidance',
       'v1':'KMeans k=3, 5 standardized inputs, n_init=10, random_state=42',
       'v2':'Same fixed k=3 centroids + 95th percentile training-distance validation guard',
       'test_inertia_baseline':base_test_inertia,
       'test_inertia_v1':test_inertia,
       'test_inertia_v2':test_inertia,
       'test_silhouette_v1':test_silhouette,
       'test_silhouette_v2':test_silhouette,
       'test_atypical_count_v1':None,
       'test_atypical_count_v2':int(atypical.sum()),
       'test_atypical_pct_v2':float(atypical.mean()*100),
       'test_allowed_segments_v1':int((pred!=high).sum()),
       'test_allowed_segments_v2':int((pred!=high).sum()),
       'test_avoided_segments_v1':int((pred==high).sum()),
       'test_avoided_segments_v2':int((pred==high).sum()),
       'test_incident_mean_baseline':baseline_mean,
       'test_incident_mean_v1_allowed':v1_mean,
       'test_incident_mean_v2_allowed':v1_mean,
       'test_incident_proxy_reduction_pct_v1':float((1-v1_mean/baseline_mean)*100),
       'test_incident_proxy_reduction_pct_v2':float((1-v1_mean/baseline_mean)*100),
       'assumed_night_trips_per_month':10000,
       'assumed_segments_per_trip':8,
       'assumed_pass_through_affected_prob_per_monthly_incident':1/20000,
       'assumed_events_baseline':float(expected_factor*baseline_mean),
       'assumed_events_v1':float(expected_factor*v1_mean),
       'assumed_events_v2':float(expected_factor*v1_mean),
       'atypical_distance_threshold':threshold,
       'retrain_policy':'Monthly data-quality review; retrain only after new trustworthy real data and drift validation; quarterly review is a proposed cadence, not a statistical estimate',
    }
    # Exact comparison to the previous deployed artifact when it is present.
    old=HERE/'fitted_model_v1.json'
    if old.exists():
       prev=json.loads(old.read_text())
       for key in ('scaler_mean','scaler_scale','centroids_scaled'):
          assert np.allclose(np.asarray(prev[key]),np.asarray(artifact[key]),rtol=1e-10,atol=1e-10),key
       print('Verified V2 base assignments exactly match V1 deployed frozen artifact.')
    (HERE/'fitted_model_v2.json').write_text(json.dumps(artifact,indent=2)+'\n')
    (HERE/'v2_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2))
    print('\nModel file:',HERE/'fitted_model_v2.json')
    print('Metrics file:',HERE/'v2_metrics.json')

if __name__=='__main__':main()
