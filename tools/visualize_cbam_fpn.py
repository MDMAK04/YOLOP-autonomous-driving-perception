import argparse
from cbam_common import *
from lib.models.cbam_fpn import build_model
from lib.core.general import non_max_suppression
import matplotlib.pyplot as plt
p=argparse.ArgumentParser()
for k in ['data','weights','splits','a1','a2','out']: p.add_argument('--'+k,required=True)
a=p.parse_args()
seed_all(42); torch.cuda.set_device(0); device=torch.device('cuda:0')
c=config(a.data,1,1,0)
ids=random.Random(42).sample(json.loads(Path(a.splits).read_text())['holdout'],3)
ds=SelectedBDD(c,False,ids)
fig,axes=plt.subplots(len(ds),5,figsize=(19,3.6*len(ds)))
mean=np.array([.485,.456,.406]); std=np.array([.229,.224,.225])
with torch.no_grad():
    for i in range(len(ds)):
        x,t,_,_=ds[i]
        img=np.clip(x.permute(1,2,0).numpy()*std+mean,0,1)
        axes[i,0].imshow(img); axes[i,0].set_title('Entrée')
        axes[i,4].axis('off')
    for j,(name,variant,weights) in enumerate([('A0','original',a.weights),('A1','original',a.a1),('A2','cbam',a.a2)],start=1):
        m=build_model(c,variant,weights).to(device).eval(); captured={}
        if variant=='cbam':
            def capture(_,args):
                channel,spatial=m.model[16].cbam.attention_maps(args[0]); captured['spatial']=spatial[0,0].cpu().numpy()
            hook=m.model[16].cbam.register_forward_pre_hook(capture)
            print('Alpha fixé :',m.model[16].alpha.item())
        for i in range(len(ds)):
            x,t,_,_=ds[i]
            img=(np.clip(x.permute(1,2,0).numpy()*std+mean,0,1)*255).astype(np.uint8).copy()
            det,da,ll=m(x[None].to(device))
            da=da.argmax(1)[0].cpu().numpy().astype(bool); ll=ll.argmax(1)[0].cpu().numpy().astype(bool)
            img[da]=(img[da]*.55+np.array([0,210,50])*.45).astype(np.uint8)
            img[ll]=[255,200,0]
            # Seuil 0,25 uniquement pour la lisibilité de la figure, pas pour les métriques officielles.
            pred=non_max_suppression(det[0],conf_thres=.25,iou_thres=.6)[0]
            for box in pred.cpu().numpy():
                x1,y1,x2,y2=map(int,box[:4]); cv2.rectangle(img,(x1,y1),(x2,y2),(255,60,50),2)
            axes[i,j].imshow(img); axes[i,j].set_title(name)
            if variant=='cbam':
                axes[i,4].imshow(captured['spatial'],cmap='inferno',vmin=0,vmax=1); axes[i,4].set_title('CBAM : attention spatiale')
        if variant=='cbam': hook.remove()
        del m; torch.cuda.empty_cache()
for ax in axes.ravel(): ax.axis('off')
fig.tight_layout(); fig.savefig(a.out,dpi=180); plt.close(fig)