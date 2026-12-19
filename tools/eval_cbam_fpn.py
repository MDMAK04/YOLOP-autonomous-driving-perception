import argparse
from cbam_common import *
from lib.models.cbam_fpn import build_model
p=argparse.ArgumentParser()
for name in ['data','weights','splits','out','name']: p.add_argument('--'+name,required=True)
p.add_argument('--checkpoint',default=None)
p.add_argument('--variant',choices=['original','cbam'],default='original')
p.add_argument('--split',choices=['dev','holdout','official'],default='official')
p.add_argument('--batch',type=int,default=16); p.add_argument('--workers',type=int,default=0)
a=p.parse_args()
seed_all(42); torch.cuda.set_device(0); device=torch.device('cuda:0')
c=config(a.data,a.batch,a.batch,a.workers)
ids=json.loads(Path(a.splits).read_text())[a.split]
ds=SelectedBDD(c,False,ids); dl=loader(ds,a.batch,a.workers)
weights=a.checkpoint or a.weights
m=build_model(c,a.variant,weights).to(device)
metrics=evaluate(m,c,ds,dl,device,a.out)
row={'name':a.name,'split':a.split,'images':len(ds),'params':sum(p.numel() for p in m.parameters()),
     'checkpoint':str(weights),**metrics}
atomic_json(row,Path(a.out)/'metrics.json')
print(json.dumps(row,indent=2))