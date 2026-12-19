import argparse, time, math, hashlib
from datetime import timedelta
from cbam_common import *
from lib.models.cbam_fpn import build_model,freeze_encoder,train_mode,FPNWithAttention
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import torch.distributed as dist


def main():
    p=argparse.ArgumentParser()
    for name in ['data','weights','splits','out']: p.add_argument('--'+name,required=True)
    p.add_argument('--variant',choices=['original','cbam'],required=True)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--until-epoch',type=int,required=True)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--eval-batch',type=int,default=16)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--fpn-lr',type=float,default=1e-5)
    p.add_argument('--alpha',type=float,required=True)
    a=p.parse_args()
    assert 0.0 <= a.alpha <= 1.0
    assert a.variant=='cbam' or a.alpha==0.0
    assert 1 <= a.until_epoch <= a.epochs
    rank=int(os.environ.get('RANK',0)); local=int(os.environ.get('LOCAL_RANK',0)); world=int(os.environ.get('WORLD_SIZE',1))
    torch.cuda.set_device(local); device=torch.device(f'cuda:{local}')
    if world>1: dist.init_process_group('nccl',timeout=timedelta(minutes=45))
    def sync():
        if world>1: dist.barrier(device_ids=[local])
    try:
        seed_all(a.seed)
        c=config(a.data,a.batch,a.eval_batch,a.workers)
        splits=json.loads(Path(a.splits).read_text())
        assert len(splits['full'])%(a.batch*world)==0, 'Choisir un batch divisant le nombre d’images'
        ds=SelectedBDD(c,True,splits['full'])
        sampler=DistributedSampler(ds,num_replicas=world,rank=rank,shuffle=True,seed=a.seed,drop_last=True)
        if rank==0:
            dev=SelectedBDD(c,False,splits['dev'])
            dl_dev=loader(dev,a.eval_batch,a.workers,seed=a.seed)
        m=build_model(c,a.variant,a.weights).to(device)
        freeze_encoder(m)

        assert len(m.model)==43
        assert m.model[16].from_==[-1,4]

        # FPN : couches 10 à 15
        for i in range(10,16):
            m.model[i].requires_grad_(True)

        fpn=[
            p for i in range(10,16)
            for p in m.model[i].parameters()
            if p.requires_grad
        ]

        fpn_ids={id(p) for p in fpn}

        params=[
            p for p in m.parameters()
            if p.requires_grad
        ]

        heads=[
            p for p in params
            if id(p) not in fpn_ids
        ]

        assert fpn and heads

        if a.variant=='cbam':
            with torch.no_grad():
                m.model[16].alpha.fill_(a.alpha)
            assert not m.model[16].alpha.requires_grad
            assert abs(m.model[16].alpha.item()-a.alpha)<1e-6
            if rank==0:
                print('Alpha fixé :',m.model[16].alpha.item(),flush=True)

        opt=torch.optim.Adam([
            {'params':fpn,'lr':a.fpn_lr},
            {'params':heads,'lr':a.lr}
        ])

        if rank==0:
            print("FPN entraînable :",sum(p.numel() for p in fpn))
            print("Autres paramètres entraînables :",sum(p.numel() for p in heads))
            print("LR FPN :",a.fpn_lr)
            print("LR Heads :",a.lr)
        scaler=torch.amp.GradScaler('cuda')
        criterion=get_loss(c,device)
        # Sauvegarde CPU compacte pour contrôler les poids et buffers gelés.
        frozen={k:v.detach().cpu().clone() for k,v in m.state_dict().items()
                if k.startswith(tuple(f'model.{i}.' for i in range(10)))} if rank==0 else None
        out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
        # Les hyperparamètres et splits doivent rester identiques lors d'une reprise.
        settings={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**{k:v for k,v in vars(a).items() if k!='until_epoch'},'world_size':world,
                  'split_sha256':hashlib.sha256(Path(a.splits).read_bytes()).hexdigest(),
                  'weights_sha256':hashlib.file_digest(open(a.weights,'rb'),'sha256').hexdigest(),
                  'source_commit':(Path(a.out).parent/'source_commit.txt').read_text().strip(),
                  'protocol_sha256':(Path(a.out).parent/'protocol_sha256.txt').read_text().strip()}
        last=out/'last.pth'; history=[]; start=1; best=-1.; best_state=None; best_epoch=0
        if last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=False)
            assert ck['settings']==settings, 'Configuration différente : utiliser un nouveau dossier de résultats.'
            m.load_state_dict(ck['state_dict'],strict=True)
            if a.variant=='cbam':
                assert abs(m.model[16].alpha.item()-a.alpha)<1e-6, 'Alpha incompatible avec la reprise'
            opt.load_state_dict(ck['optimizer']); scaler.load_state_dict(ck['scaler'])
            history=ck['history']; start=ck['epoch']+1; best=ck['best']
            if rank==0: best_state=ck['best_state_dict']; best_epoch=ck['best_epoch']
            del ck
            if rank==0: print('Reprise à epoch',start,flush=True)
        runner=DDP(m,device_ids=[local],output_device=local,broadcast_buffers=False) if world>1 else m
        if rank==0:
            atomic_json(settings,out/'settings.json')
            print('GPU :',world,'| batch global :',a.batch*world,'| entraînables :',sum(p.numel() for p in params),flush=True)
            if not history:
                initial=evaluate(m,c,dev,dl_dev,device,out/'dev',0)
                history=[{'epoch':0,'train_loss':None,'train_seconds':None,**initial}]
                atomic_json(history,out/'history.json')
            else:
                atomic_save({'epoch':best_epoch,'variant':a.variant,'state_dict':best_state},out/'best.pth')
                atomic_json(history,out/'history.json')
        sync()
        if start>a.until_epoch:
            if rank==0: print('Bloc déjà terminé.')
            return
        for epoch in range(start,a.until_epoch+1):
            seed_all(a.seed+epoch*1000+rank)
            sampler.set_epoch(epoch)
            dl=loader(ds,a.batch,a.workers,sampler=sampler,drop=True,seed=a.seed+epoch*1000+rank)
            train_mode(m)
            loss_sum=0.; count=0; start_time=time.perf_counter()
            progress=tqdm(dl,desc=f'{a.variant} {epoch}/{a.epochs}',disable=rank!=0)
            for images,targets,_,shapes in progress:
                images=images.to(device,non_blocking=True)
                targets=[t.to(device,non_blocking=True) for t in targets]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda',dtype=torch.float16): outputs=runner(images)
                # Loss en float32, notamment pour CIoU et BCE.
                loss,_=criterion(([x.float() for x in outputs[0]],outputs[1].float(),outputs[2].float()),targets,shapes,m)
                if not torch.isfinite(loss).all(): raise RuntimeError('Loss non finie')
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                loss_sum+=loss.item(); count+=1
                if rank==0 and count%25==0: progress.set_postfix(loss=round(loss_sum/count,4))
            del progress,dl,images,targets,outputs,loss
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            duration=time.perf_counter()-start_time
            agg=torch.tensor([loss_sum,count],device=device,dtype=torch.float64)
            if world>1: dist.all_reduce(agg)
            torch.cuda.empty_cache()
            if rank==0:
                # Un seul GPU pour valider, l'autre attend ; même batch pour A0/A1/A2.
                metrics=evaluate(m,c,dev,dl_dev,device,out/'dev',epoch)
                assert all(math.isfinite(v) for v in metrics.values()), 'Métriques non finies'
                assert all(torch.equal(m.state_dict()[k].cpu(),v) for k,v in frozen.items()), 'Encodeur modifié'
                score=metrics['score']
                row={'epoch':epoch,'train_loss':float(agg[0]/agg[1]),'train_seconds':duration,**metrics}
                if isinstance(m.model[16],FPNWithAttention):
                    assert abs(m.model[16].alpha.item()-a.alpha)<1e-6
                    row['alpha']=m.model[16].alpha.item()
                history.append(row)
                state={'epoch':epoch,'variant':a.variant,'state_dict':{k:v.detach().cpu().clone() for k,v in m.state_dict().items()}}
                if score>best:
                    best=score; best_epoch=epoch; best_state=state['state_dict']
                # Le checkpoint de reprise est la source de vérité ; best et history en dérivent.
                atomic_save({**state,'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),
                    'settings':settings,'history':history,'best':best,'best_epoch':best_epoch,
                    'best_state_dict':best_state},last)
                atomic_save({'epoch':best_epoch,'variant':a.variant,'state_dict':best_state},out/'best.pth')
                atomic_json(history,out/'history.json')
                print(json.dumps(row),flush=True)
                del state
            sync()
        if rank==0: print('Bloc terminé. Checkpoints :',out,flush=True)
    finally:
        if world>1 and dist.is_initialized(): dist.destroy_process_group()

if __name__=='__main__': main()