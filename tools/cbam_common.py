import os, sys, json, random, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from lib.config import cfg
from lib.dataset import BddDataset, AutoDriveDataset
from lib.core.function import validate
from lib.core.loss import get_loss

cv2.setNumThreads(0)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def config(data, batch, eval_batch, workers):
    c = cfg.clone(); c.defrost()
    c.GPUS = (0,)
    c.WORKERS = workers
    c.TRAIN.BATCH_SIZE_PER_GPU = batch
    c.TEST.BATCH_SIZE_PER_GPU = eval_batch
    c.TEST.PLOTS = False; c.TEST.SAVE_JSON = False; c.TEST.SAVE_TXT = False
    c.TRAIN.PLOT = False
    for flag in ['SEG_ONLY','DET_ONLY','ENC_SEG_ONLY','ENC_DET_ONLY','DRIVABLE_ONLY','LANE_ONLY']:
        c.TRAIN[flag] = False
    c.DATASET.DATAROOT = str(Path(data)/'images')
    c.DATASET.LABELROOT = str(Path(data)/'det_annotations')
    c.DATASET.MASKROOT = str(Path(data)/'da_seg_annotations')
    c.DATASET.LANEROOT = str(Path(data)/'ll_seg_annotations')
    c.freeze(); return c

class SelectedBDD(BddDataset):
    def __init__(self,c,train,ids):
        self.selected = set(ids)
        tf = transforms.Compose([transforms.ToTensor(),
             transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        super().__init__(cfg=c,is_train=train,inputsize=c.MODEL.IMAGE_SIZE,transform=tf)
        assert len(self.db)==len(self.selected)
    def _get_db(self):
        self.mask_list = sorted(p for p in self.mask_list if p.stem in self.selected)
        return super()._get_db()

def loader(ds,batch,workers,sampler=None,shuffle=False,drop=False,seed=42):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds,batch_size=batch,num_workers=workers,sampler=sampler,
        shuffle=shuffle,drop_last=drop,pin_memory=True,
        collate_fn=AutoDriveDataset.collate_fn,generator=g)

def evaluate(model, c, ds, dl, device, out, epoch=0):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    model.eval()
    criterion=get_loss(c,device)
    da,ll,det,loss,_,times=validate(epoch,c,dl,ds,model,criterion,
        str(out),str(out),writer_dict=None,logger=logging.getLogger('cbam'),device=device)
    d = {'det_precision':float(det[0]),'det_recall':float(det[1]),'map50':float(det[2]),
         'map5095':float(det[3]),'da_miou':float(da[2]),'lane_recall':float(ll[0]),
         'lane_iou':float(ll[1]),'lane_miou':float(ll[2]),'eval_loss':float(loss),
         'inference_ms':float(times[0])*1000,'nms_ms':float(times[1])*1000}
    d['total_ms']=d['inference_ms']+d['nms_ms']
    d['fps']=1000/d['total_ms'] if d['total_ms'] else 0.
    # Score de sélection : trois métriques ramenées à [0,1], poids égaux.
    d['score']=(d['map50']+d['da_miou']+d['lane_iou'])/3
    return d

def atomic_json(data,path):
    path=Path(path); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2,allow_nan=False)); tmp.replace(path)

def atomic_save(data,path):
    path=Path(path); tmp=path.with_suffix('.tmp'); torch.save(data,tmp); tmp.replace(path)