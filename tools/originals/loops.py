import numpy as np, subprocess, sys
from PIL import Image
W,H,N,FPS=1080,2400,120,15
Y,X=np.mgrid[0:H,0:W].astype(np.float32); u=X/W; v=Y/H
TAU=2*np.pi
def enc(name,fn):
    p=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-c:v","libx264","-preset","veryfast","-crf","22","-pix_fmt","yuv420p","-movflags","+faststart",f"out/{name}.mp4"],stdin=subprocess.PIPE)
    for k in range(N):
        f=np.clip(fn(k/N*TAU),0,255).astype(np.uint8)
        if k==N//3: Image.fromarray(f).resize((360,800),Image.LANCZOS).save(f"out/{name}_thumb.jpg",quality=88)
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait(); print(name)
def pal(t,a,b,c,d): return (a+b*np.cos(TAU*(c*t[...,None]+d)))*255

def chrome(t):
    x=u*3; y=v*6
    f=np.sin(x*2.1+np.sin(y*1.3+t)*1.6+np.cos(t))+np.sin(y*1.7+np.sin(x*2.4-t)*1.4)
    g=0.5+0.5*np.sin(f*2.2)
    base=np.stack([g,g,g],-1)**1.6
    tint=pal(f*0.15,np.array([.55,.55,.6]),np.array([.35,.35,.4]),np.array([1,1,1]),np.array([0,.1,.2]))/255
    return base*tint*255*1.1
pts=None
def galaxy(t):
    global pts
    if pts is None:
        r=np.random.default_rng(1); n=90000
        arm=r.integers(0,4,n); rad=r.random(n)**0.7*0.48
        ang=arm*TAU/4+rad*9+r.normal(0,0.25,n)*(0.3+rad)
        pts=(rad,ang,r.random(n))
    rad,ang,b=pts
    a=ang+t/4  # quarter turn per loop: 4 arms → seamless
    px=(0.5+rad*np.cos(a))*W; py=(0.5+rad*np.sin(a)*1.0)*H*0.5+H*0.25
    img=np.zeros((H,W),np.float32); ok=(px>=0)&(px<W)&(py>=0)&(py<H)
    np.add.at(img,(py[ok].astype(int),px[ok].astype(int)),0.5+b[ok])
    from scipy.ndimage import gaussian_filter
    g=gaussian_filter(img,2.2)*60+gaussian_filter(img,14)*600
    core=np.exp(-(((X-W/2)/90)**2+((Y-H/2)/90)**2))
    col=np.stack([g*0.75+core*255,g*0.55+core*200,g*1.0+core*160],-1)
    return col+np.array([4,2,10])
def aurora(t):
    img=np.zeros((H,W,3),np.float32)+(np.array([4,8,20])*(1-v[...,None])+np.array([2,4,10])*v[...,None])
    for k,(cx,col) in enumerate([(0.3,[40,255,150]),(0.55,[90,190,255]),(0.75,[180,90,255])]):
        disp=0.12*np.sin(v*5+t+k*2)+0.05*np.sin(v*13-2*t+k)
        band=np.exp(-((u-cx-disp)/0.07)**2)*np.clip(v/0.3,0,1)*np.clip((0.85-v)/0.4,0,1)
        ray=0.6+0.4*np.sin(u*90+np.sin(v*3+t)*4)
        img+=band[...,None]*ray[...,None]*np.array(col)*0.8
    return img
def dots(t):
    img=np.zeros((H,W,3),np.float32)+12
    step=36; gx=(X%step)-step/2; gy=(Y%step)-step/2; cx=(X//step)*step+step/2; cy=(Y//step)*step+step/2
    r=np.sqrt((cx-W/2)**2+(cy-H*0.55)**2)/W
    s=0.5+0.5*np.sin(r*14-t*2)
    rad=2+s*11; d=np.sqrt(gx**2+gy**2); m=np.clip(rad-d,0,1)
    red=(np.sin(r*14-t*2)>0.97)
    col=np.where(red[...,None],np.array([229,38,42]),np.array([235,235,235])*(0.35+0.65*s[...,None]))
    return img*(1-m[...,None])+col*m[...,None]
def synth(t):
    img=(np.array([20,4,40])*(1-v[...,None])+np.array([255,60,140])*v[...,None]*1.0)
    hz=0.58
    sun=np.sqrt((u-0.5)**2*(W/H)**2+(v-0.44)**2)<0.17
    stripes=~((v>0.46)&(np.sin((v-0.46)*300)>0.3))
    scol=np.array([255,220,90])*(1-(v[...,None]-0.27)/0.34)+np.array([255,60,140])*((v[...,None]-0.27)/0.34)
    img=np.where((sun&stripes)[...,None]&(v<hz)[...,None],scol,img)
    g=v>hz; z=1/np.maximum(v-hz,1e-3)*0.05
    gxl=np.abs(((u-0.5)*z*8)%1-0.5)<0.03*z*8*0.3+0.004
    dv=np.maximum(v-hz,1e-3); ph=(0.2/dv+t/TAU)%1; dph=0.2/dv**2/H
    gzl=np.minimum(ph,1-ph)<np.maximum(dph*2.5,0.004)
    line=(gxl|gzl)&g
    img=np.where(g[...,None],np.array([14,2,30]),img)
    img=np.where(line[...,None],np.array([255,70,220])*np.clip(1.6-z,0.3,1)[...,None],img)
    return img
def ink(t):
    x=u*4; y=v*8
    q=np.sin(x+np.sin(y*0.7+t)*1.5)+np.cos(y*0.5-np.cos(x*0.8-t)*1.2)
    r=np.sin(x*1.3+q*1.7+np.sin(t))+np.cos(y*0.9+q*1.3-np.cos(t))
    k=0.5+0.5*np.sin(r*1.4)
    c1=np.array([10,14,40]); c2=np.array([20,150,170]); c3=np.array([240,90,150])
    a=np.clip(k*2,0,1)[...,None]; b=np.clip(k*2-1,0,1)[...,None]
    return c1*(1-a)+c2*a*(1-b)+c3*b
for name,fn in [("liquid_chrome",chrome),("galaxy_swirl",galaxy),("aurora_flow",aurora),("dot_wave",dots),("synthwave",synth),("ink_bloom",ink)]:
    if len(sys.argv)<2 or name in sys.argv: enc(name,fn)
