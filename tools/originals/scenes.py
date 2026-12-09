import numpy as np
from PIL import Image, ImageFilter, ImageDraw
W,H=1440,3200
rng=np.random.default_rng(7)
Y,X=np.mgrid[0:H,0:W].astype(np.float32)

def grad(stops):
    t=Y/H; img=np.zeros((H,W,3),np.float32)
    ps=[s[0] for s in stops]; cs=[np.array(s[1],np.float32) for s in stops]
    for c in range(3): img[...,c]=np.interp(t,ps,[x[c] for x in cs])
    return img
def noise1d(n,octs=6,seed=0,rough=0.5):
    r=np.random.default_rng(seed); out=np.zeros(n)
    for o in range(octs):
        k=2**o*3; pts=r.uniform(-1,1,k+2); xs=np.linspace(0,k,n)
        out+=np.interp(xs,np.arange(k+2),pts)*rough**o
    return out
def ridge(base,amp,seed,octs=7,rough=0.55,sharp=False):
    n=noise1d(W,octs,seed,rough)
    if sharp: n=1-np.abs(n)*1.4
    return (base-amp*n)*H  # y per column (pixels)
def layer_mask(yline,soft=1.5):
    return np.clip((Y-yline[None,:])/soft+0.5,0,1)
def comp(img,mask,color):
    m=mask[...,None]; return img*(1-m)+np.array(color,np.float32)*m
def glow(img,cx,cy,r,color,strength):
    d=np.sqrt((X-cx)**2+(Y-cy)**2)
    g=np.exp(-(d/r)**2)*strength
    return img+np.array(color,np.float32)[None,None,:]*g[...,None]
def disc(img,cx,cy,r,color):
    d=np.sqrt((X-cx)**2+(Y-cy)**2); m=np.clip(r-d+0.5,0,1)
    return comp(img,m,color)
def stars(img,n,ymax,seed=1):
    r=np.random.default_rng(seed)
    xs=r.integers(0,W,n); ys=(r.random(n)**1.6*ymax*H).astype(int); b=r.random(n)**3
    for x,y,v in zip(xs,ys,b):
        s=1 if v<0.7 else 2
        img[max(0,y-s+1):y+s,max(0,x-s+1):x+s]+=255*(0.35+0.65*v)
    return img
def pines(mask_img,yline,count,hmin,hmax,seed,spread=(0,W)):
    r=np.random.default_rng(seed); d=ImageDraw.Draw(mask_img)
    for _ in range(count):
        x=r.uniform(*spread); base=yline[int(np.clip(x,0,W-1))]+r.uniform(5,40)
        h=r.uniform(hmin,hmax); w=h*0.32
        for k in range(7):
            f=k/7; ty=base-h*(1-f*0.15)+h*f*0.85
            ww=w*(0.25+0.75*f)
            d.polygon([(x,base-h+h*f*0.8-h*0.18),(x-ww,ty+h*0.12),(x+ww,ty+h*0.12)],fill=255)
        d.rectangle([x-w*0.06,base-h*0.1,x+w*0.06,base+20],fill=255)
def grain(img,s=4):
    return img+np.random.default_rng(3).normal(0,s,img.shape[:2])[...,None]
def save(name,bg,fgmask,fgcolor,fgshade=None):
    bg=np.clip(grain(bg),0,255).astype(np.uint8)
    Image.fromarray(bg).save(f"out/{name}_bg.jpg",quality=92)
    m=np.clip(fgmask,0,1)
    if fgshade is None: fgshade=np.broadcast_to(np.array(fgcolor,np.float32),(H,W,3))
    rgba=np.dstack([np.clip(grain(np.array(fgshade,np.float32),3),0,255),m*255]).astype(np.uint8)
    Image.fromarray(rgba,"RGBA").save(f"out/{name}_fg.png",optimize=True)
    # preview composite
    full=bg.astype(np.float32)*(1-m[...,None])+rgba[...,:3]*m[...,None]
    Image.fromarray(full.astype(np.uint8)).resize((360,800),Image.LANCZOS).save(f"out/{name}_thumb.jpg",quality=88)

def vgrad(top,bot,y0,y1):
    t=np.clip((Y-y0)/(y1-y0),0,1)[...,None]; return np.array(top,np.float32)*(1-t)+np.array(bot,np.float32)*t

# 1 Moon Peaks
img=grad([(0,(8,12,32)),(0.45,(28,40,86)),(0.75,(70,78,130)),(1,(90,96,140))])
img=stars(img,1400,0.6)
img=glow(img,1000,780,520,(120,140,220),0.55); img=disc(img,1000,780,150,(236,238,250)); img=glow(img,1000,780,190,(255,255,255),0.25)
for i,(b,a,c) in enumerate([(0.52,0.10,(58,66,112)),(0.60,0.12,(40,46,86)),(0.70,0.12,(26,30,60))]):
    img=comp(img,layer_mask(ridge(b,a,10+i,sharp=True)),c)
fy=ridge(0.30,-0.0,99)  # base
x=np.arange(W); peak=0.20+0.55*np.clip(np.abs(x-880)/700,0,1)**1.3+0.03*noise1d(W,7,5)
fy=peak*H
fm=layer_mask(fy).copy()
mi=Image.fromarray((fm*255).astype(np.uint8)); pines(mi,fy,26,140,320,4,(0,520)); pines(mi,fy,22,140,300,6,(1150,1440))
fm=np.asarray(mi,np.float32)/255
shade=vgrad((30,34,70),(8,10,24),0.2*H,0.9*H)
save("moon_peaks",img,fm,None,shade)

# 2 Ember Dunes
img=grad([(0,(40,18,60)),(0.35,(190,70,60)),(0.55,(250,150,70)),(0.7,(255,200,120)),(1,(255,210,140))])
img=glow(img,500,1750,600,(255,190,110),0.6); img=disc(img,500,1750,210,(255,236,190))
for i,(b,a,c) in enumerate([(0.62,0.05,(214,110,70)),(0.70,0.06,(170,74,54)),(0.80,0.06,(120,46,42))]):
    img=comp(img,layer_mask(H*(b-a*np.sin(x/W*np.pi*(1.3+i*0.4)+i*1.7))/H*np.ones(1)) if False else layer_mask((b-a*np.sin(x/W*np.pi*(1.3+i*0.4)+i*1.7))*H),c)
dy=(0.26+0.62*((x/W)**1.6))*H
fm=layer_mask(dy)
mi=Image.fromarray((fm*255).astype(np.uint8)); d=ImageDraw.Draw(mi)
# lone acacia on dune crest
tx,ty=360,int(dy[360])
d.line([(tx,ty),(tx+10,ty-330)],fill=255,width=26)
for dx,dy2 in [(-120,-420),(150,-440),(40,-470)]: d.line([(tx+10,ty-300),(tx+dx,ty+dy2)],fill=255,width=14)
d.ellipse([tx-330,ty-560,tx+360,ty-400],fill=255)
fm=np.asarray(mi,np.float32)/255
shade=vgrad((70,26,36),(30,10,20),0.25*H,0.95*H)
save("ember_dunes",img,fm,None,shade)

# 3 Neon Skyline
img=grad([(0,(10,6,30)),(0.5,(50,14,80)),(0.78,(180,40,120)),(1,(255,90,140))])
img=stars(img,500,0.4,5)
r=np.random.default_rng(9); sky=np.zeros((H,W),np.float32)
bi=Image.new("L",(W,H),0); bd=ImageDraw.Draw(bi); win=Image.new("L",(W,H),0); wd=ImageDraw.Draw(win)
xx=0
while xx<W:
    bw=r.integers(60,160); top=int(H*r.uniform(0.55,0.72)); bd.rectangle([xx,top,xx+bw,H],fill=255)
    for wy in range(top+20,H,34):
        for wx in range(xx+10,xx+bw-12,24):
            if r.random()<0.35: wd.rectangle([wx,wy,wx+10,wy+14],fill=255)
    xx+=bw+r.integers(0,12)
bm=np.asarray(bi,np.float32)/255; wm=np.asarray(win,np.float32)/255
img=comp(img,bm,(36,14,56)); img=img+wm[...,None]*np.array([255,170,90])*0.8
fi=Image.new("L",(W,H),0); fd=ImageDraw.Draw(fi); edge=Image.new("L",(W,H),0); ed=ImageDraw.Draw(edge)
for (x0,x1,top,ant) in [(-20,250,620,True),(250,380,1400,False),(1170,1460,760,True)]:
    fd.rectangle([x0,top,x1,H],fill=255); ed.line([(x0,top),(x1,top)],fill=255,width=6); ed.line([(x1-3,top),(x1-3,H)],fill=255,width=4)
    if ant: fd.rectangle([(x0+x1)//2-6,top-260,(x0+x1)//2+6,top],fill=255); ed.ellipse([(x0+x1)//2-14,top-280,(x0+x1)//2+14,top-252],fill=255)
fm=np.asarray(fi,np.float32)/255; em=np.asarray(edge.filter(ImageFilter.GaussianBlur(3)),np.float32)/255
shade=np.broadcast_to(np.array([14,6,26],np.float32),(H,W,3)).copy()+em[...,None]*np.array([255,60,200])
fm=np.clip(fm+em,0,1)
save("neon_skyline",img,fm,None,shade)

# 4 Aurora Fjord
img=grad([(0,(4,10,22)),(0.5,(10,30,50)),(0.72,(20,50,70)),(1,(6,16,28))])
img=stars(img,1200,0.6,8)
for k in range(3):
    cx=W*(0.2+0.3*k); band=np.exp(-((X-cx-180*np.sin(Y/420+k))/(120+40*k))**2)*np.clip((Y-300)/600,0,1)*np.clip((1900-Y)/700,0,1)
    img+=band[...,None]*np.array([40,255,160]if k!=1 else[120,200,255])*0.55
mt=ridge(0.60,0.12,21,sharp=True); img=comp(img,layer_mask(mt),(14,26,40))
water=Y>0.70*H; refl=np.flipud(img[int(0.40*H):int(0.70*H)]); img[int(0.70*H):int(0.70*H)+refl.shape[0]]=refl*0.45+np.array([4,12,22])
fy=np.full(W,0.82*H)
mi=Image.fromarray((layer_mask(fy)*255).astype(np.uint8)); pines(mi,np.full(W,0.86*H),30,500,1500,11,(-80,430)); pines(mi,np.full(W,0.86*H),28,500,1400,12,(1050,1520))
fm=np.asarray(mi,np.float32)/255
save("aurora_fjord",img,fm,(4,10,16))

# 5 Sakura Dusk
img=grad([(0,(60,40,110)),(0.4,(200,120,170)),(0.7,(255,190,190)),(1,(255,220,210))])
img=glow(img,720,1900,500,(255,230,200),0.5)
for i,(b,a,c) in enumerate([(0.70,0.04,(170,110,160)),(0.78,0.05,(120,80,130)),(0.88,0.04,(80,50,96))]):
    img=comp(img,layer_mask(ridge(b,a,30+i,octs=5,rough=0.45)),c)
bi=Image.new("L",(W,H),0); d=ImageDraw.Draw(bi); bl=Image.new("L",(W,H),0); dl=ImageDraw.Draw(bl)
r=np.random.default_rng(14)
def branch(x,y,ang,ln,wd,depth):
    if depth==0 or wd<2: 
        for _ in range(18):
            px,py=x+r.normal(0,60),y+r.normal(0,50); s=r.uniform(10,24); dl.ellipse([px-s,py-s,px+s,py+s],fill=255)
        return
    x2,y2=x+ln*np.cos(ang),y+ln*np.sin(ang)
    d.line([(x,y),(x2,y2)],fill=255,width=int(wd))
    for da in (-0.45,0.35): branch(x2,y2,ang+da+r.normal(0,0.15),ln*0.72,wd*0.66,depth-1)
branch(1500,240,np.pi*0.86,560,70,7)
fm_b=np.asarray(bi,np.float32)/255; fm_l=np.asarray(bl.filter(ImageFilter.GaussianBlur(1.5)),np.float32)/255
fm=np.clip(fm_b+fm_l,0,1)
shade=np.broadcast_to(np.array([46,24,40],np.float32),(H,W,3)).copy()
shade=shade*(1-fm_l[...,None])+np.array([255,170,200])*fm_l[...,None]*(1-fm_b[...,None])+np.array([46,24,40])*fm_l[...,None]*fm_b[...,None]
save("sakura_dusk",img,fm,None,shade)

# 6 Red Planet
img=np.zeros((H,W,3),np.float32)+np.array([4,4,10])
img=stars(img,2600,1.0,21)
neb=np.exp(-(((X-400)/600)**2+((Y-900)/500)**2))+0.6*np.exp(-(((X-1100)/500)**2+((Y-1500)/700)**2))
img+=neb[...,None]*np.array([90,30,120])*0.6
px,py,pr=900,1450,620
d2=((X-px)**2+(Y-py)**2); inside=np.clip(pr-np.sqrt(d2)+0.5,0,1)
lit=np.clip(((X-px)*-0.6+(Y-py)*-0.8)/pr*0.9+0.35,0,1)
bands=0.5+0.5*np.sin((Y-py)/38+np.sin((X-px)/140)*1.5)
pcol=np.array([200,80,50])[None,None,:]*(0.6+0.4*bands[...,None])*lit[...,None]
img=img*(1-inside[...,None])+pcol*inside[...,None]
img=glow(img,px,py,pr*1.08,(255,120,80),0.0)
rim=np.exp(-((np.sqrt(d2)-pr)/18)**2)*np.clip(lit*1.5,0,1); img+=rim[...,None]*np.array([255,150,110])*0.7
fy=(0.42+0.45*np.clip(np.abs(x-180)/1100,0,1)**0.8+0.03*noise1d(W,8,40))*H
fm=layer_mask(fy)
shade=vgrad((60,24,24),(14,6,8),0.3*H,0.95*H)
save("red_planet",img,fm,None,shade)
print("done")
