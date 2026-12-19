import argparse
from cbam_common import *
from lib.models.cbam_fpn import build_model, freeze_encoder, train_mode
p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--weights'); p.add_argument('--splits'); a=p.parse_args()
seed_all(42); device=torch.device('cuda:0'); torch.cuda.set_device(0)
c=config(a.data,2,2,0)
ids=json.loads(Path(a.splits).read_text())['full'][:4]
ds=SelectedBDD(c,True,ids)
x,t,_,shapes=next(iter(loader(ds,2,0)))
x=x.to(device); t=[y.to(device) for y in t]
m0=build_model(c,'original',a.weights).to(device).eval()
m=build_model(c,'cbam',a.weights).to(device).eval()
with torch.no_grad():
    h=m.model[16].register_forward_hook(lambda _,i,o: print('FPN + CBAM :',tuple(o.shape)))
    y0=m0(x); y=m(x); h.remove()
    for u,v in zip([y0[0][0],*y0[1:]], [y[0][0],*y[1:]]):
        assert u.shape==v.shape and torch.isfinite(v).all()
        print('Sortie :',tuple(v.shape))
    assert y[1].shape == t[1].shape and y[2].shape == t[2].shape
    assert sum(p.numel() for p in m.parameters())-sum(p.numel() for p in m0.parameters())==8290
print('Dimensions et valeurs finies : OK ; ajout : 8 290 paramètres')
del m0,y0,y
freeze_encoder(m); train_mode(m)
opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=1e-4)
criterion=get_loss(c,device)
for step in range(2):
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda',dtype=torch.float16):
        out=m(x)
    loss,_=criterion(([z.float() for z in out[0]],out[1].float(),out[2].float()),t,shapes,m)
    assert torch.isfinite(loss).all()
    loss.backward()
    alpha=m.model[16].alpha
    grad=sum(p.grad.abs().sum().item() for p in m.model[16].cbam.parameters() if p.grad is not None)
    assert not alpha.requires_grad
    assert grad>0 and np.isfinite(grad), 'Gradient CBAM nul ou non fini'
    opt.step()
    print('Pas',step+1,'Loss',loss.item(),'alpha',alpha.item(),'gradient CBAM',grad)
assert all(p.grad is None for i in range(16) for p in m.model[i].parameters())
print('Test technique terminé : gradients et paramètres gelés vérifiés.')