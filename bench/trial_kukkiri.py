"""「くっきり」の試作（作りかけ）。まだどの命令からも使っていない。本体に入れる時に、書き直す。

    python bench/trial_kukkiri.py 絵.png 出力.png [--small]          縦横 4 倍の絵を書く（出力_塗り.png・出力_線.png も）

  1. ぼけを取る      kirei で直した絵から始めて、4 倍の細かさで、平らな塗りと切り立った境になるように解く（solve4）
  2. 下地            境の途中の色を、両側のどちらかへ寄せ切る。ぼかして縮めると入力に戻るように、外れを足しては寄せ直す（ground）
  3. 線を取る        暗い線を、中心・太さ・色・両側の塗りの色の並びとして取り出す（lines）。読めない所は、同じ線の読めた所から埋める（even）
  4. 塗り            線のあった所を、両側の色で塗り分け、塗りと塗りの境を引き直す（sides・borders）
  5. 線を引く        インクの量はそのままに、細く濃く引く（brush）。縮めて入力と比べ、位置と量を直す（tune）
  6. 歯止め          それでも入力と食い違う所は、下地に戻す（back）。鼻やほくろのような小さな印が消えない

  7. きれいへ戻す    細かすぎて読み違えた所（小さな目など）は、「きれい」の絵に戻す（safe）

結果（2026-12-26）：
  - 目の幅がおよそ 17 px より大きい絵では、崩れず、「きれい」より線がなめらかで、面のざらつきも少ない（もともとの絵 3 枚を、0.34〜1 倍で試した）
  - 目の幅がおよそ 15 px より小さく、髪の線が詰まった絵（2 枚）では、瞳が四角く崩れ、髪に黒い線が増えた。線を淡くして（small=True）、
    safe で戻すと、崩れない
  - 輪郭に「無かった線」を足して、1〜2 段濃い色で埋める試しは、物には効くが、顔では崩れるので採らない
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ND
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zrebytescale import clear as C                          # noqa: E402
from zrebytescale import inking as IK                        # noqa: E402
from zrebytescale import kirei as K                          # noqa: E402
from zrebytescale.clear import LUMA, shrink, soft      # noqa: E402
from zrebytescale.draw.linetween import thin8                # noqa: E402
from zrebytescale.draw.vecline import _trace                 # noqa: E402
from zrebytescale.inking import _at as _look                 # noqa: E402
from zrebytescale.inking import ramp, small                  # noqa: E402

REACH=2.6                                   # 入力の px：線の中心から、両側の地までの距離の上限
SEEN=(5.,12.)                               # 0〜255：線と見なす谷の深さ
STEP=(6.,14.)                               # 0〜255：境と見なす段差（いちばん違う色で）
LONG=1.5                                    # 入力の px：これより短い線は取らない
EVEN=(2.2,1.5)                             # 入力の px：線に沿ってそろえる長さ（位置、色と量）
FINE=.45                                    # 入力の px：引き直す線の、いちばん細い太さ
DARKER=2.1                                  # 見えている線を、何倍の濃さまで集めるか（その分、細くなる）
TAPER=1.8,2.3                               # 量÷深さ（いちばん細い線の何倍か）：線の多くの所がこれより太ければ、先の細い形
MOVE=-1.; STAY=.2; BORDER=dict(gap=2.,g0=1.2,g1=1.,stay=.15,long=4.,share=.6)
CLOSE=1.5                                   # 入力の px：隣の線がこれより近い所では、その側の色は読めない
GAP=4.                                      # 入力の px：読めない所をまたいで、同じ線の前後から埋める長さ
_w=np.linspace(0,8,400); _r=np.where(_w>0,_w/np.maximum(erf(_w/2/2**.5),1e-9),(2*np.pi)**.5)/(2*np.pi)**.5      # 線の太さ（ぼけ σ の何倍か）→ 量÷深さ が、いちばん細い線の何倍か

def _at(a,x,y,most=30000):
    """(x, y) の所の値。remap は 32767 行までなので、分けて見る"""
    return _look(a,x,y) if len(x)<=most else np.concatenate([_look(a,x[i:i+most],y[i:i+most]) for i in range(0,len(x),most)])

def axis(xx,yy,xy,s,dark=True):
    d=np.sqrt((xx-yy)**2+4*xy*xy)+1e-6; big=(xx+yy+d)/2; w=np.maximum(big,0); a,b=soft(np.float32((xx-yy)/d*w),.35*s),soft(np.float32(2*xy/d*w),.35*s); n=np.sqrt(a*a+b*b)+1e-6; return *IK._axis(np.float32(a/n),np.float32(b/n)),np.float32(big)

def trace(on,s,long=LONG):
    """細い筋 → 線ごとの点と、横切る向き（そろえた物）"""
    out=[]; many=cv2.filter2D(np.uint8(on),cv2.CV_8U,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)-1
    for p,_ in _trace(on):
        if len(p)<long*s: continue
        ends=many[p[0]]>=3,many[p[-1]]>=3
        p=np.float32(p); d=np.gradient(ND.gaussian_filter1d(p,.8*s,axis=0,mode="nearest"),axis=0); k=np.hypot(d[:,0],d[:,1])+1e-6; out.append((np.float32(np.column_stack([p[:,1],p[:,0],-d[:,0]/k,d[:,1]/k])),ends))
    return out

def shoulder(q,s):
    """中心から外へ見て、坂が終わる所（最初の平らな所か、次の坂との間）。q：(点, 0..n) → 位置（見つからない時は n）"""
    d=np.diff(q,axis=1); n=d.shape[1]; k=np.arange(n)[None]; m=int(round(1.7*s)); top=d[:,:m].argmax(1); best=d[np.arange(len(d)),top]; stop=(k>top[:,None])&(d<np.maximum(.22*best,.25)[:,None]); at=np.where(stop.any(1),stop.argmax(1),n); return np.where(best<=.5,0,at)

def bounded(l,r,good,size,s):
    """両側の幅を、同じ線の、はっきり読めた所の幅までにおさえる"""
    whole=[np.median(q[good]) if good.sum()>=8 else 1.2*s for q in (l,r)]; a=0
    for k,_ in size:
        b=a+k; g=good[a:b]
        for q,w in ((l,whole[0]),(r,whole[1])):
            v=q[a:b]; t=np.median(v[g]) if g.sum()>=max(4,.15*k) else w; q[a:b]=np.minimum(v,np.maximum(1.3*t,3))
        a=b
    return l,r

def crowd(px,py,NX,NY,size,shape,n):
    """横切る向きの両側で、隣の線までの距離（px。無ければ大きな値）"""
    own=np.float32(np.repeat(np.arange(1,len(size)+1),[k for k,_ in size])); h,w=shape; page=np.zeros(shape,np.float32); page[np.clip(np.rint(py).astype(int),0,h-1),np.clip(np.rint(px).astype(int),0,w-1)]=own; page=cv2.dilate(page,np.ones((3,3),np.uint8)); out=[]
    for f in (-1,1):
        t=f*np.arange(1,2*n+1,dtype=np.float32); q=np.concatenate([cv2.remap(page,px[i:i+30000,None]+t*NX[i:i+30000,None],py[i:i+30000,None]+t*NY[i:i+30000,None],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT) for i in range(0,len(px),30000)]); other=(q>0)&(q!=own[:,None]); out.append(np.where(other.any(1),other.argmax(1)+2,99))
    return out

def cuts(V,y,Q,s,step=False):
    """線を横切る断面を読む。step：線でなく、塗りと塗りの境"""
    size=[(len(q),e) for q,e in Q]; px,py,NX,NY=np.concatenate([q for q,_ in Q]).T; n=int(round(REACH*s)); t=np.arange(-n,n+1,dtype=np.float32); at=np.arange(len(px)); m=max(1,int(round(.5*s)))
    def cut(A): return _at(A,px[:,None]+t*NX[:,None],py[:,None]+t*NY[:,None])
    for _ in range(2):                      # 中心を、谷の底・いちばん急な所へ寄せる
        q=cut(y)[:,n-m-1:n+m+2]; q=-np.abs(q[:,2:]-q[:,:-2]) if step else q[:,1:-1]; k=q.argmin(1); c=np.clip(k,1,2*m-1); e=np.clip(.5*(q[at,c-1]-q[at,c+1])/np.maximum(q[at,c-1]+q[at,c+1]-2*q[at,c],1e-3),-1,1)*(k==c)+k-m; px,py=np.float32(px+e*NX),np.float32(py+e*NY)
    Y,Z=cut(y),cut(V); far=max(1,int(round(.25*s)))
    if step: way=np.where(Y[:,n+1]>=Y[:,n-1],1,-1)[:,None]; r,l=shoulder(Y[:,n:]*way,s),shoulder(-Y[:,n::-1]*way,s)
    else: r,l=shoulder(Y[:,n:],s),shoulder(Y[:,n::-1],s)
    good=(l<n)&(r<n)&(l>0)&(r>0); l,r=bounded(np.float32(l),np.float32(r),good,size,s); gl,gr=crowd(px,py,NX,NY,size,y.shape,n); l,r=np.minimum(np.rint(l),np.maximum(gl//2,1)).astype(int),np.minimum(np.rint(r),np.maximum(gr//2,1)).astype(int)
    def colour(k,way,gap): return (Z[at,np.clip(n+way*k,0,2*n)]+Z[at,np.clip(n+way*np.minimum(k+far,np.maximum(gap//2,k)),0,2*n)])/2
    R,L=colour(r,1,gr),colour(l,-1,gl); return size,px,py,NX,NY,Y,Z,L,R,np.where(gl>CLOSE*s,l,0),np.where(gr>CLOSE*s,r,0),t,n

def split(size,**kw):
    out,a=[],0
    for k,e in size: out.append({"ends":e,**{q:v[a:a+k] for q,v in kw.items()}}); a+=k
    return out

def grid(y): h,w=y.shape; return np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))

def lines(V,s,least=6.):
    """V：描く細かさの絵の、暗い線を取る → 線ごとの、中心・両側の色・インクの量（色ごと）・深さ・線の届く幅・確かさ"""
    y=soft(V@LUMA,.3*s); xx,yy,xy=(cv2.Sobel(y,cv2.CV_32F,a,b,ksize=3)/4 for a,b in ((2,0),(0,2),(1,1))); nx,ny,lam=axis(xx,yy,xy,s); gx,gy=grid(y); a,b=_at(y,gx+nx,gy+ny),_at(y,gx-nx,gy-ny); Q=trace(thin8((y<=a+.02)&(y<=b+.02)&(lam*s*s>least)),s)
    if not Q: return []
    size,px,py,NX,NY,Y,Z,L,R,l,r,t,n=cuts(V,y,Q,s); at=np.arange(len(px)); deep=np.minimum(Y[at,n-l],Y[at,n+r])-Y[:,n]; side=np.where((t<0)[None,:,None],L[:,None],R[:,None]); inside=((t[None]<=r[:,None])&(t[None]>=-l[:,None]))[...,None]; ink=((side-Z)*inside).sum(1)
    M,G=(L+R)/2,R-L; mm,mg,gg=(M*M).sum(1),(M*G).sum(1),(G*G).sum(1); ma,ga=(M*ink).sum(1),(G*ink).sum(1)     # 中心のわずかなずれを、色から見積もる：線は「両側の色を、同じ割合だけ暗くした物」に近い
    shift=np.clip((mg*ma-mm*ga)/(mm*(gg+900.)-mg*mg+1e-3),-.6*s,.6*s)*np.clip((np.sqrt(gg)-15)/40,0,1); ink=ink+shift[:,None]*G; px,py=px+MOVE*shift*NX,py+MOVE*shift*NY; depth=M@LUMA-Z[:,n]@LUMA
    w=np.float32(ramp(np.where((l>0)&(r>0)&(ink@LUMA>0),deep,0),*SEEN)); return split(size,x=px,y=py,L=L,R=R,ink=ink@LUMA,deep=depth,core=Z[:,n],seen=np.float32((l>0)&(r>0)),l=np.float32(l),r=np.float32(r),w=w)

def borders(V,s,ready=None):
    """塗りと塗りの境を取る（線は、もう抜いてある）"""
    g=soft(V,.3*s); x,y=cv2.Sobel(g,cv2.CV_32F,1,0)/8,cv2.Sobel(g,cv2.CV_32F,0,1)/8; nx,ny,big=axis((x*x).sum(2),(y*y).sum(2),(x*y).sum(2),s); big=np.sqrt(big); gx,gy=grid(big); a,b=_at(big,gx+nx,gy+ny),_at(big,gx-nx,gy-ny); on=(big>=a-1e-3)&(big>=b-1e-3)&(big*s>5.)
    if ready is not None: on&=ready<.2
    Q=trace(thin8(on),s,2*LONG)
    if not Q: return []
    y=(g@LUMA); size,px,py,NX,NY,Y,Z,L,R,l,r,t,n=cuts(V,y,Q,s,True); D=R-L; step=np.abs(D).max(1); u=D/(np.linalg.norm(D,axis=1)[:,None]+1e-3); q=(Z*u[:,None]).sum(2); steep=np.abs(q[:,n-1:n+3]-q[:,n-2:n+2]).max(1); wide=np.linalg.norm(D,axis=1)/np.maximum(steep,1e-3)
    w=np.float32(ramp(np.where((l>0)&(r>0),step,0),*STEP)); return split(size,x=px,y=py,L=L,R=R,wide=wide,l=np.float32(l),r=np.float32(r),w=w)

def steady(P,s,least):
    """線ごとに、「線」か「先の細い形（毛先・まつ毛の端）」かを決める。形は、ここでは触らない（両側の縁を、境として立てる）。線は、太さを、同じ線の、ふつうに
    読めた所でそろえる：隣の影とくっついて太く見えた所も、同じ線として続ける。ただし、両側とも線の色に近い所は、太い物の中に入っているので、そこで止める"""
    for p in P:
        rho=np.maximum(p["ink"],0)/np.maximum(p["deep"],3.); good=p["w"]>.5; p["all"]=None; p["side"]=p["w"]
        if good.sum()<LONG*s: continue
        k=float(ramp(np.quantile(rho[good],.75)/least,*TAPER)); p["w"]=p["w"]*(1-k)
        if k>.5: continue
        usual=np.median(rho[good]); fine=good&(rho<1.25*usual)
        if fine.sum()<4: continue
        L,R,deep=np.median(p["L"][fine],0)@LUMA,np.median(p["R"][fine],0)@LUMA,np.median(p["deep"][fine]); near=np.maximum(p["L"]@LUMA-L,p["R"]@LUMA-R); inside=np.float32(near<-.45*deep)
        p["w"]=p["w"]*np.float32(1-ramp(rho/usual,1.25,1.6)); p["all"]=np.float32(1-ND.maximum_filter1d(inside,int(.5*s)|1)); p["side"]=np.maximum(p["w"],p["seen"])
    return P

def even(P,s,keys,gap=GAP,g0=EVEN[0],g1=EVEN[1],stay=.3,long=LONG,share=0.):
    """線に沿ってそろえる。読めない所は、同じ線の、読めた所から埋める → 線ごとの表：x y L(3) R(3) l r 生きている度合い ＋ keys"""
    out=[]
    for p in P:
        w=p["w"]; n=len(w)
        if (w>.5).sum()<max(long*s,share*n): continue
        side=p.get("side",w); size=int(gap*s)|1; live=p["all"] if p.get("all") is not None else ND.minimum_filter1d(ND.maximum_filter1d(np.pad(w,size,mode="constant"),size),size)[size:-size]; at=np.arange(n); seen=w>.35
        fill=lambda v,seen:np.interp(at,at[seen],v[seen]) if v.ndim==1 else np.stack([np.interp(at,at[seen],c[seen]) for c in v.T],1)
        keep=np.clip(np.minimum(at,at[::-1])/(1.5*g0*s),0,1); dx,dy=((ND.gaussian_filter1d(v,g0*s,mode="nearest")-v)*keep for v in (p["x"],p["y"])); k=np.minimum(1,stay*s/np.maximum(np.hypot(dx,dy),1e-3)); x,y=p["x"]+dx*k,p["y"]+dy*k
        def near(v,seen): return ND.gaussian_filter1d(fill(v,seen),.7*s,axis=0,mode="nearest")
        def flat(v,seen=seen): v=fill(v,seen); v=ND.median_filter(v,size=(int(1.5*s)|1,)+(1,)*(v.ndim-1),mode="nearest"); return ND.gaussian_filter1d(v,g1*s,axis=0,mode="nearest")
        k=int(2*s); q=np.pad(np.float32(live),k,mode="edge"); q[:k]*=p["ends"][0]; q[-k:]*=p["ends"][1]; live=ND.gaussian_filter1d(q,.7*s)[k:-k]; out.append(np.float32(np.column_stack([x,y,*(near(p[k],side>.35) for k in ("L","R")),*(flat(p[k],side>.35) for k in ("l","r")),live,*(flat(p[k]) for k in keys)])))
    return out

def lay(P,shape,reach):
    """各 px に、いちばん近い線の、その場所の値を配る → (px の行・列, 線からの符号つきの距離, 端からはみ出た長さ, 値)"""
    h,w=shape; A=np.concatenate(P); of=np.concatenate([np.full(len(p),i) for i,p in enumerate(P)]); same=of[1:]==of[:-1]; mid=(A[1:]+A[:-1])/2; B=np.vstack([A,mid[same]]); src=np.concatenate([np.arange(len(A)),np.flatnonzero(same)])
    px,py=np.rint(B[:,0]).astype(int),np.rint(B[:,1]).astype(int); ok=(px>=0)&(px<w)&(py>=0)&(py<h); far=np.ones((h,w),np.uint8); idx=np.zeros((h,w),np.int32); idx[py[ok],px[ok]]=src[ok]; far[py[ok],px[ok]]=0
    D,(iy,ix)=ND.distance_transform_edt(far,return_indices=True); yy,xx=np.nonzero(D<=reach+1); i=idx[iy[yy,xx],ix[yy,xx]]; best=np.full(len(i),1e9,np.float32); seg=np.zeros(len(i),np.int64); u=np.zeros(len(i),np.float32); over=np.zeros(len(i),np.float32); sd=np.zeros(len(i),np.float32); n=len(A)
    first,last=np.append(True,~same),np.append(~same,True)
    for o in (-2,-1,0,1):
        j=np.clip(i+o,0,n-2); fine=(of[j]==of[j+1])&(of[j]==of[i]); a,b=A[j,:2],A[j+1,:2]; d=b-a; m=(d*d).sum(1)+1e-9; ox,oy=xx-a[:,0],yy-a[:,1]; v=(ox*d[:,0]+oy*d[:,1])/m; c=np.clip(v,0,1); ex,ey=ox-c*d[:,0],oy-c*d[:,1]; dist=np.where(fine,np.hypot(ex,ey),1e9); go=dist<best; best=np.where(go,dist,best); seg=np.where(go,j,seg); u=np.where(go,c,u)
        out=np.where((v<0)&first[j],-v,np.where((v>1)&last[j+1],v-1,0))*np.sqrt(m); over=np.where(go,out,over); sd=np.where(go,(-ox*d[:,1]+oy*d[:,0])/np.sqrt(m),sd)
    val=A[seg]*(1-u[:,None])+A[np.minimum(seg+1,n-1)]*u[:,None]; return yy,xx,np.where(over>0,sd,np.sign(sd)*best),over,val

def sides(V,at,much=1.):
    """線・境のまわりを、両側の色で塗り分けた絵"""
    yy,xx,d,over,b=at; L,R,l,r,live=b[:,2:5],b[:,5:8],b[:,8],b[:,9],np.clip(b[:,10],0,1); half=np.clip(.5+d,0,1)[:,None]; side=L*(1-half)+R*half; band=np.where(d<0,l,r); inb=np.clip(1-(np.abs(d)-band)/1.5,0,1)*np.clip(1-over/1.5,0,1)*live*much; out=V.copy(); out[yy,xx]+=(side-V[yy,xx])*inb[:,None]; return out

def brush(P,s,shape,ends,fine,gain):
    """線の表 → (lay の結果, 線の濃さ, 線の色, 線の太さ)"""
    line,tint=np.zeros(shape,np.float32),np.zeros((*shape,3),np.float32); at=lay(P,shape,REACH*s+1); yy,xx,d,over,b=at; L,R,live,lum,deep,core=b[:,2:5],b[:,5:8],np.clip(b[:,10],0,1),np.maximum(b[:,11],0),np.maximum(b[:,12],3.),np.maximum(b[:,13:16],0); M=(L+R)/2; m=M@LUMA
    to=np.minimum(deep*DARKER*gain,np.maximum(m-ends[0],1.)); wide=np.maximum(lum/to,.25); to=np.where(wide<fine*s,lum/(wide*fine*s)**.5,to); wide=np.maximum(wide,np.minimum((wide*fine*s)**.5,fine*s))
    a=M+(core-M)*(to/deep)[:,None]; b_=core*np.clip((m-to)/np.maximum(core@LUMA,1.),0,1)[:,None]; apart=np.clip((np.abs(R-L).max(1)-20)/40,0,1)[:,None]; col=np.clip(a*(1-apart)+b_*apart,0,255); cov=np.clip(.5+wide/2-np.abs(d),0,1)*np.clip(1-over/1.5,0,1)*np.minimum(wide,1)*live; line[yy,xx]=cov; tint[yy,xx]=col; return at,line,tint

def tune(P,r,s,sig,much=.7):
    """入力との外れ r（描く細かさに広げた物）から、線の位置と、インクの量を直す"""
    n=int(round(2*sig)); t=np.arange(-n,n+1,dtype=np.float32); g=np.exp(-t*t/(2*sig*sig))/(sig*(2*np.pi)**.5); dg=-t/sig**2*g; out=[]
    for p in P:
        q=ND.gaussian_filter1d(p[:,:2],.5*s,axis=0,mode="nearest"); d=np.gradient(q,axis=0); k=np.hypot(d[:,0],d[:,1])+1e-6; nx,ny=-d[:,1]/k,d[:,0]/k; Z=_at(r,p[:,:1]+t*nx[:,None],p[:,1:2]+t*ny[:,None]); L,R=p[:,2:5],p[:,5:8]; M,G=(L+R)/2,R-L
        ink=M*(p[:,11]/np.maximum(M@LUMA,8.))[:,None]; g0,g1=(g*g).sum(),(dg*dg).sum(); zg,zd=np.einsum("ntc,t->nc",Z,g),np.einsum("ntc,t->nc",Z,dg)      # 外れ = c·(−G g ＋ ink g') ＋ a·(−M g)
        aa=(G*G).sum(1)*g0+(ink*ink).sum(1)*g1+60*g0; bb=(M*M).sum(1)*g0+900*g0; ab=(G*M).sum(1)*g0; u=-(G*zg).sum(1)+(ink*zd).sum(1); v=-(M*zg).sum(1); det=aa*bb-ab*ab; c,a=(u*bb-v*ab)/det,(v*aa-u*ab)/det; live=np.clip(p[:,10],0,1); w=live+1e-3
        smooth=lambda e:ND.gaussian_filter1d(e*w,.8*s,mode="nearest")/ND.gaussian_filter1d(w,.8*s,mode="nearest"); c,a=np.clip(smooth(c),-.35*s,.35*s)*much,smooth(a)*much; p=p.copy(); p[:,0]+=c*nx; p[:,1]+=c*ny; p[:,11]=np.maximum(p[:,11]+a*(M@LUMA),.15*p[:,11]); out.append(np.float32(p))
    return out

def crisp(X,s,rounds=4):
    """境の途中の色を、両側のどちらかへ寄せ切る（線や境として追えない、こみ入った所のための下地）。最後に、縁に沿ってならして、段々を消す"""
    for i in range(rounds):
        F=IK.Flow(X,s); X=F.along(X,.5,np.clip(F.sure*1.4-.25,0,1)); X=IK.shock(X,F,1.)
    F=IK.Flow(X,s); return F.along(soft(X,.12*s),.7,np.clip(F.sure*1.6-.3,0,1))

def redraw(X,s,ends=(0.,255.),fine=FINE,gain=1.,edges=True,say=True,check=None,turns=3,ground=None):
    """(線を抜いた塗りの絵, 引き直した絵, (線の濃さ, 線の色))"""
    H=X if ground is None else ground; base,line,tint=H,np.zeros(X.shape[:2],np.float32),np.zeros_like(X); T=lines(X,s); least=1.4*s
    if T:
        rho=np.concatenate([np.maximum(p["ink"],0)/np.maximum(p["deep"],3.) for p in T]); sure=np.concatenate([(p["w"]>.8)&(p["deep"]>15) for p in T]); least=float(np.clip(np.quantile(rho[sure],.2) if sure.sum()>50 else 1.4*s,.8*s,2.*s))
    P=even(steady(T,s,least),s,("ink","deep","core"),stay=STAY)
    def put(P,at):
        base=sides(H,at); yy,xx,d,over,b=at; near=np.zeros(X.shape[:2],np.float32); near[yy,xx]=np.clip(1.5-(np.abs(d)-np.where(d<0,b[:,8],b[:,9]))/s,0,1)*np.clip(1.5-over/s,0,1)*np.clip(b[:,10],0,1); r=2*int(round(.8*s))+1; return base+(cv2.morphologyEx(base,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r,r)))-base)*soft(near,1.)[...,None]      # 抜き残しのごみ
    if P:
        at,line,tint=brush(P,s,X.shape[:2],ends,fine,gain); base=put(P,at); A=np.concatenate(P)
        for _ in range(turns if check else 0):
            r=check[0](base*(1-line[...,None])+tint*line[...,None]); P=tune(P,cv2.resize(r,X.shape[1::-1],interpolation=cv2.INTER_CUBIC),s,check[1]*s); at,line,tint=brush(P,s,X.shape[:2],ends,fine,gain); base=put(P,at)
        if say: print("   線",len(P),"本",len(A),"点 いちばん細い線の比 %.2f px"%(least/s),end="")
    if edges:
        E=even(borders(base,s,None),s,("wide",),**BORDER)
        if E:
            A=np.concatenate(E); w=A[:,11]; least=float(np.clip(np.quantile(w[A[:,10]>.8],.2),.8*s,2.5*s)) if (A[:,10]>.8).sum()>50 else 1.4*s; at=lay(E,X.shape[:2],REACH*s+1); base=sides(base,at,1-ramp(at[4][:,11]/least,1.5,2.4)); 
            if say: print("  境",len(E),"本 %.2f px"%(least/s),end="")
    return base,base*(1-line[...,None])+tint*line[...,None],(line,tint)

def solve4(f,dirt,X,k=4,flat=.1,steps=(.012,.064,.3),turns=2,power=.4):
    p=C.POWER; C.POWER=power; F=C.ycc(f); n=dirt.noise; s=C.Wave(F,k,(dirt.blur,dirt.bleed,dirt.bleed),(n,max(n*.8,.8),max(n*.8,.8)),(0,dirt.blots,dirt.blots),dirt.over); X=C.ycc(X); proof=C.Proof(f,k,dirt)
    for be in steps:
        for _ in range(turns):
            x,y=C.gaps(proof.cut(X)); m=C._size(x,y); sx,sy=C._slow(x,m,k),C._slow(y,m,k); x,y=x-sx,y-sy; t=np.maximum(1-flat/be*C._size(x,y)**(power-2),0); x,y=x*t+sx,y*t+sy; X=s.solve(be*s.D+C.HOLD,be*(np.roll(x,1,1)-x+np.roll(y,1,0)-y)+C.HOLD*X)
    C.POWER=p; return np.clip(C.rgb(proof.cut(X)),0,255)

def miss(out,f,dirt):
    """描いた絵を、ぼかして縮めた時の、入力との食い違い"""
    return f-shrink(small(out,out.shape[1]//f.shape[1]//2),dirt.blur,dirt.over)

def ground(X,f,dirt,turns=2,much=.7):
    H,add=crisp(X,4),0
    for _ in range(turns): add=add+much*cv2.resize(miss(H,f,dirt),H.shape[1::-1],interpolation=cv2.INTER_CUBIC); H=np.clip(crisp(np.float32(X+add),3),0,255)
    return H

def back(o,H,r,lo=7,hi=16):
    """食い違う所だけ、下地に戻す"""
    a=cv2.GaussianBlur(np.abs(r).max(2),(0,0),.8); w=cv2.dilate(np.clip((a-lo)/(hi-lo),0,1),np.ones((3,3),np.uint8)); w=np.clip(cv2.resize(cv2.GaussianBlur(w,(0,0),.7),o.shape[1::-1],interpolation=cv2.INTER_CUBIC),0,1)[...,None]; return o*(1-w)+H*w,w[...,0]

def safe(out,kirei,f,dirt,lo=2.5,hi=7.):
    """入力との食い違いが「きれい」より大きい所だけ、「きれい」に戻す"""
    a=np.abs(miss(out,f,dirt)).max(2)-.6*np.abs(miss(kirei,f,dirt)).max(2); w=np.clip((cv2.GaussianBlur(np.maximum(a,0),(0,0),1.)-lo)/(hi-lo),0,1); w=cv2.GaussianBlur(cv2.dilate(w,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))),(0,0),1.2); w=np.clip(cv2.resize(w,out.shape[1::-1],interpolation=cv2.INTER_CUBIC),0,1)[...,None]; return out*(1-w)+kirei*w

def kukkiri(rgb,small=False):
    """RGB（uint8）→ (縦横 4 倍の絵, 塗り, (線の濃さ, 線の色))。small：目や髪が細かい、小さい人物の絵（線を淡く、少なく）"""
    global DARKER,SEEN
    DARKER,SEEN=(1.35,(12.,30.)) if small else (2.1,(5.,12.)); h,w=rgb.shape[:2]; a=np.dstack([rgb,np.full((h,w),255,np.uint8)]); way=K.decide(a); f=np.float32(rgb); true=way.dirt.over
    if small: way.dirt.over=0.
    if way.stretched>1: f=K._less(f,way.stretched); h,w=f.shape[:2]; a=np.dstack([np.uint8(np.clip(np.rint(f),0,255)),np.full((h,w),255,np.uint8)])
    d=way.dirt; b=np.float32(K.enlarge(a,(w*4,h*4),way=K.Way(d,1.,way.cel,way.ends))[0][...,:3]); e=16; pad=lambda q,k:cv2.copyMakeBorder(q,e*k,e*k,e*k,e*k,cv2.BORDER_REFLECT)
    X=solve4(pad(f,1),d,pad(b,4))[e*4:-e*4,e*4:-e*4]; H=ground(X,f,d); base,out,line=redraw(X,4,ends=np.quantile(X@LUMA,(.002,.998)),ground=H,say=False,check=(lambda q:miss(q,f,d),(d.blur**2+1/12)**.5)); out=back(out,H,miss(out,f,d))[0]; d.over=true; return safe(out,b,f,d),base,line

if __name__=="__main__":
    src,dst=Path(sys.argv[1]),Path(sys.argv[2]); t=time.time(); out,base,(line,tint)=kukkiri(np.asarray(Image.open(src).convert("RGB")),"--small" in sys.argv); put=lambda a:np.uint8(np.clip(np.rint(a),0,255))
    Image.fromarray(put(out)).save(dst); Image.fromarray(put(base)).save(dst.with_name(dst.stem+"_塗り.png")); Image.fromarray(np.dstack([put(tint),put(line*255)])).save(dst.with_name(dst.stem+"_線.png")); print(f"{dst} {out.shape[1]}×{out.shape[0]} px {time.time()-t:.1f} 秒")
