import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
base=Path('.')
t=pq.read_table(base/'data/processed/fixed_splits/treatment_train.parquet').to_pandas()
train=pq.read_table(base/'data/processed/fixed_splits/train.parquet', columns=['source','project','issue_id','original_label']).to_pandas()
print('rows',len(t),'train_rows',len(train),'columns',list(t.columns))
print('unique treatment ids',t[['source','project','issue_id']].drop_duplicates().shape[0])
print('is_audited',t.is_audited.value_counts(dropna=False).to_dict())
print('treatment labels',t.treatment_label.value_counts(dropna=False).to_dict())
print('audited label populated',int(t.audited_label.notna().sum()))
print('original labels',t.original_label.value_counts(dropna=False).to_dict())
print('changed',int((t.treatment_label!=t.original_label).sum()))
print('changed by direction',t.loc[t.treatment_label!=t.original_label].groupby(['original_label','treatment_label']).size().to_dict())
print('unaudited changed',int(((~t.is_audited)&(t.treatment_label!=t.original_label)).sum()))
print('audited mismatch treatment/audited',int((t.loc[t.is_audited,'treatment_label']!=t.loc[t.is_audited,'audited_label']).sum()))
print('unaudited audited_label nonnull',int(t.loc[~t.is_audited,'audited_label'].notna().sum()))
merged=train.merge(t[['source','project','issue_id','original_label','treatment_label','is_audited']],on=['source','project','issue_id'],how='outer',suffixes=('_train','_t'))
print('identity outer',merged._merge.value_counts().to_dict())
print('original label mismatch',int((merged.original_label_train!=merged.original_label_t).sum()))
print('audit records present?',Path('outputs/results/audited_train_10000/audited_records.json').exists())
if Path('outputs/results/audited_train_10000/audited_records.json').exists():
 a=json.loads(Path('outputs/results/audited_train_10000/audited_records.json').read_text(encoding='utf-8'))
 print('audit json count',len(a))
 amap={(str(x['source']),str(x['project']),str(x['issue_id'])):str(x['judge_label']).lower() for x in a}
 aud=t[t.is_audited].copy(); keys=list(zip(aud.source.astype(str),aud.project.astype(str),aud.issue_id.astype(str)))
 print('audited id count',len(keys),'missing audit json',sum(k not in amap for k in keys),'judge mismatches',sum(amap.get(k)!=str(v).lower() for k,v in zip(keys,aud.audited_label)))
