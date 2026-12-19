"""Internal image triage. Input from stdin only. No network, file output or image logging."""
import os
os.environ.update(OPENCV_IO_MAX_IMAGE_PIXELS='18000000',OPENCV_IO_MAX_IMAGE_WIDTH='6400',OPENCV_IO_MAX_IMAGE_HEIGHT='6400',OPENCV_LOG_LEVEL='SILENT',OMP_NUM_THREADS='2')
import json,base64,sys,pathlib
import numpy as np, cv2 as cv, onnxruntime as ort
cv.setNumThreads(2)
base=pathlib.Path(__file__).resolve().parent
if not (base/'captions.json').exists():base=base/'HMB28'/'vision'
ort.disable_telemetry_events()
opt=ort.SessionOptions();opt.intra_op_num_threads=3;opt.inter_op_num_threads=1;opt.log_severity_level=4
clip=ort.InferenceSession(str(base/'vision_model_quantized.onnx'),opt,providers=['CPUExecutionProvider'])
labels=list(json.loads((base/'captions.json').read_text(encoding='utf-8')))
text=np.load(base/'captions.npy',allow_pickle=False)
def scene(im):
 h,w=im.shape[:2];d=min(h,w)
 center=im[(h-d)//2:(h-d)//2+d,(w-d)//2:(w-d)//2+d]
 ratio=224/max(h,w)
 a=cv.resize(im,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv.INTER_AREA)
 whole=np.full((224,224,3),119,dtype=np.uint8);y,x=(224-a.shape[0])//2,(224-a.shape[1])//2
 whole[y:y+a.shape[0],x:x+a.shape[1]]=a
 views=np.stack([cv.resize(center,(224,224),interpolation=cv.INTER_AREA),whole],axis=0)
 rgb=views[:,:,:,::-1].astype(np.float32)/255
 data=(rgb-[0.48145466,0.4578275,0.40821073])/[0.26862954,0.26130258,0.27577711]
 v=clip.run(None,{'pixel_values':np.ascontiguousarray(data.transpose(0,3,1,2),dtype=np.float32)})[0]
 return (v/np.linalg.norm(v,axis=1,keepdims=True))@text.T
def limit(im,maxd=1360):
 h,w=im.shape[:2];s=min(1,maxd/max(w,h))
 return im if s>=1 else cv.resize(im,(max(1,round(s*w)),max(1,round(s*h))),interpolation=cv.INTER_AREA)
def gray(im):return cv.cvtColor(im,cv.COLOR_BGR2GRAY)
def quality(im):
 g=gray(limit(im,768));lo,hi=np.percentile(g,(2,98))
 return [round(float(x),3) for x in [lo,hi,g.std(),cv.Laplacian(cv.GaussianBlur(g,(3,3),0),cv.CV_32F).var()]]
def geometry(ref,im):
 # Independent local features, perspective fit and a check against the entire rectified design.
 ref=limit(ref,940);im=limit(im)
 h,w=ref.shape[:2]; H,W=im.shape[:2]
 sift=cv.SIFT_create(nfeatures=3000,contrastThreshold=.022)
 g=gray(ref);f=gray(im)
 out={}
 detector=lambda x:sift.detectAndCompute(cv.createCLAHE(clipLimit=2,tileGridSize=(5,5)).apply(x),None)
 keyA,A=detector(g);keyB,B=detector(f)
 if A is None or B is None or min(len(A),len(B))<8:return out
 def root(a):return np.sqrt(a/(a.sum(axis=1)[:,None]+1e-7))
 matches=cv.BFMatcher().knnMatch(root(A),root(B),k=2)
 good=[];seen=set()
 for m,n in sorted(matches,key=lambda t:t[0].distance):
  if m.distance<.79*n.distance and m.trainIdx not in seen:
   good.append(m);seen.add(m.trainIdx)
 out.update(matches=len(good))
 if len(good)<7:return out
 a=np.float32([keyA[m.queryIdx].pt for m in good]);b=np.float32([keyB[m.trainIdx].pt for m in good])
 T,mask=cv.findHomography(a,b,cv.RANSAC,4,maxIters=1800)
 if T is None or not np.isfinite(T).all():return out
 mask=mask.ravel().astype(bool)
 n=int(mask.sum())
 cov=cv.contourArea(cv.convexHull(a[mask]))/(w*h)
 out.update(n=n,frac=round(n/len(good),3),cov=round(cov,3))
 if n<7 or cov<.025:return out
 corners=np.float32([[0,0],[w,0],[w,h],[0,h]])
 q=cv.perspectiveTransform(corners[None],T)[0]
 if not np.isfinite(q).all() or not cv.isContourConvex(q):return out
 area=cv.contourArea(q,oriented=True)/(H*W)
 v=q[[1,2,3,0]]-q;length=np.linalg.norm(v,axis=1)
 if min(length)<30 or area<.015 or area>2:return out
 shape=(length[0]+length[2])/(length[1]+length[3])*h/w
 upright=bool(v[0,0]>.8*length[0] and v[1,1]>.8*length[1] and -v[2,0]>.8*length[2] and -v[3,1]>.8*length[3])
 inside=bool((q[:,0]>=0).all() and (q[:,1]>=0).all() and (q[:,0]<W).all() and (q[:,1]<H).all())
 out.update(area=round(area,3),upright=upright,inside=inside,shape=round(float(shape),3))
 if not .50<shape<1.86:return out
 warp=cv.warpPerspective(im,T,(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
 def thumb(x):return cv.resize(x,(96,144),interpolation=cv.INTER_AREA).astype(np.float32)[3:-6,3:-3]
 x,y=thumb(ref),thumb(warp)
 def similarity(x,y):
  xx=x-x.mean();yy=y-y.mean()
  return round(float((xx*yy).mean()/(x.std()*y.std()+.001)),3)
 corr=similarity(x,y)
 # Evaluate worst individual tile: local changes can disappear into a high global score.
 diff=np.abs((x-y)-np.clip(np.median(x-y,axis=(0,1)),-38,38))
 tile=float(diff.reshape(9,15,6,15,3).mean(axis=(1,3,4)).max())
 out.update(corr=corr,err=round(float(diff.mean()),2),worst=round(tile,1))
 return out

def compare_panel(ref,im):
 """Second geometry estimate from physical panel edges. This does not use the background in the reference."""
 im=limit(im,1300);a=gray(im);h,w=a.shape;rh,rw=ref.shape[:2]
 ref192=cv.resize(ref,(144,240),interpolation=cv.INTER_AREA).astype(np.float32)
 best={};seen=set()
 def regions():
  g=cv.GaussianBlur(a,(5,5),0)
  for t in (35,80):
   yield cv.morphologyEx(cv.Canny(g,t,2*t),cv.MORPH_CLOSE,np.ones((7,7),np.uint8))
  for t in (48,100,150,190,215):
   yield cv.inRange(a,t,255)
   yield cv.inRange(g,t,255)
 for mask in regions():
  for c in cv.findContours(mask,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
   area=cv.contourArea(c)/(w*h)
   if not .055<area<.925:continue
   q=cv.approxPolyDP(c,.025*cv.arcLength(c,True),True)
   if len(q)!=4 or not cv.isContourConvex(q):continue
   q=q[:,0,:].astype(np.float32)
   if cv.contourArea(q,oriented=True)<0:q=q[::-1]
   q=np.roll(q,-np.argmin(q.sum(axis=1)),axis=0).copy()
   if q[:,0].min()<3 or q[:,1].min()<3 or q[:,0].max()>w-4 or q[:,1].max()>h-4:continue
   k=tuple((q/4).astype(int).ravel())
   if k in seen:continue
   seen.add(k)
   v=q[[1,2,3,0]]-q;l=np.linalg.norm(v,axis=1)
   if min(l)<72 or v[0,0]<.85*l[0] or v[1,1]<.85*l[1] or -v[2,0]<.85*l[2] or -v[3,1]<.85*l[3]:continue
   shape=(l[0]+l[2])/(l[1]+l[3])*rh/rw
   if not .72<shape<1.38:continue
   T=cv.getPerspectiveTransform(q,np.float32([[0,0],[143,0],[143,239],[0,239]]))
   warp=cv.warpPerspective(im,T,(144,240)).astype(np.float32)
   # align local variations by a constrained affine registration, never mirror
   togray=lambda x:cv.cvtColor(x,cv.COLOR_BGR2GRAY)/255
   A=togray(ref192);B=togray(warp)
   try:cc,M=cv.findTransformECC(A,B,np.eye(2,3,dtype=np.float32),cv.MOTION_AFFINE,(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,45,.0002),None,5)
   except cv.error:continue
   if cc<.25 or min(M[0,0],M[1,1])<.88 or max(M[0,0],M[1,1])>1.16 or max(abs(M[0,1]),abs(M[1,0]))>.085 or abs(M[0,2])>12 or abs(M[1,2])>19:continue
   registered=cv.warpAffine(warp,M,(144,240),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)
   x=ref192[4:228,4:140];y=registered[4:228,4:140]
   d=np.abs(x-y-np.clip(np.median(x-y,axis=(0,1)),-32,32))
   A,B=togray(x),togray(y)
   corr=float(((A-A.mean())*(B-B.mean())).mean()/(A.std()*B.std()+1e-7))
   if corr>best.get('score',0):
    best=dict(score=round(corr,3),err=round(float(d.mean()),2),worst=round(float(d.reshape(14,16,8,17,3).mean(axis=(1,3,4)).max()),1),area=round(area,3))
 return best

# No score is exposed as a probability of correct construction.
def decode(raw):
 if not raw:return None
 b=base64.b64decode(raw,validate=True)
 if len(b)>3800000:raise ValueError()
 out=cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_COLOR)
 if out is None:raise ValueError()
 return out
def inspect(job):
 im=decode(job['photo'])
 ref=decode(job['ref'])
 lo,hi,sd,lap=quality(im)
 def result(state,code,why):
  return dict(state=state,code=code,reason=why)
 if min(im.shape[:2])<144 or max(im.shape[:2])<340:
  return result('fix','small','画面太小。请靠近物料，用原相机拍清版面和周边。')
 if hi<38 or lo>224 or sd<6 or hi-lo<16:
  return result('fix','light','过暗、过亮或反差太低。请调整光线，避开反光后补拍。')
 if lap<1.25:
  return result('fix','blur','画面模糊，无法核对。请点按版面重新对焦，稳住手机再拍。')
 if ref is None:return result('pending','no_ref','缺少该款的参考图，请主管核对物料与位置。')
 if not job.get('panel',False):
  return result('pending','unsupported','该物料不属于已支持的平面标牌，请主管核实。')
 sim=scene(im)
 if not np.isfinite(sim).all():raise ValueError()
 focus=int(sim[0].argmax()); full=int(sim[1].argmax())
 g=geometry(ref,im)
 votes={'ceiling':'天花板或顶面管道','floor':'地面','sky':'天空'}
 if focus==full and labels[full] in votes and g.get('n',0)<9:
  margin=sim[:,full]-np.delete(sim,full,axis=1).max(axis=1)
  if np.min(margin)>.031 and np.min(sim[:,full])>.268:
   return result('fix',labels[full],'画面主要是'+votes[labels[full]]+'，看不清指定物料。请正对物料，拍全四角及周边。')
 def present():return (sim[:,5:].max(axis=1)>=sim.max(axis=1)-.009).all() and sim[:,5:].max(axis=1).min()>.24
 if g.get('area',0)>.93 and g.get('corr',0)>.95:
  return result('fix','no_site','画面与参考图几乎重合。请退后一步，拍入安装边缘和周围环境。')
 if present() and g.get('n',0)>=22 and g.get('frac',0)>=.42 and g.get('cov',0)>=.045:
  p=compare_panel(ref,im)
  direct=(g.get('inside') and g.get('upright') and .06<g['area']<.90 and .77<g['shape']<1.3 and g['cov']>.12 and g.get('corr',0)>.93 and g.get('err',99)<13 and g.get('worst',255)<56)
  aligned=(p.get('score',0)>.90 and p.get('err',99)<14 and p.get('worst',255)<66)
  if aligned or direct:
   if not job.get('single'):return result('pending','repeated','版面接近，但同款有多处或多款共用参考图，无法确认具体点位。')
   return result('auto','match','单一点位，版面特征、方向、主色和外框吻合。仅核对可见版面。')
 if present():
  return result('pending','unverified_design','看到了标牌或展板，但没能对上指定版面。请核对图文、方向和位置。')
 return result('pending','unverified_scene','场景可见，未能确认指定物料。请核对安装位置和版面。')
if __name__=='__main__':
 try:
  job=json.loads(sys.stdin.buffer.read(11000000))
  try:r=inspect(job)
  except (ValueError,cv.error):r={'invalid':True}
  sys.stdout.write(json.dumps(r,ensure_ascii=True))
 except Exception:sys.exit(2)
