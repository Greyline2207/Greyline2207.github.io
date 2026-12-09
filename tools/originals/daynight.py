import sys
sys.argv=['x']
exec(open('scenes.py').read().split('# 1 Moon Peaks')[0])  # reuse helpers
def scene(name, title, palettes, fgfn):
    fm, shade = fgfn()
    for i,(sky,sun,mts,stars_on,moon) in enumerate(palettes):
        img=grad(sky)
        if stars_on: img=stars(img,1400,0.6,3+i)
        if sun: cx,cy,r,col,gl=sun; img=glow(img,cx,cy,r*3.2,gl,0.55); img=disc(img,cx,cy,r,col)
        if moon: img=glow(img,1000,800,500,(120,140,220),0.45); img=disc(img,1000,800,140,(236,238,250))
        for k,(b,a,c) in enumerate(mts): img=comp(img,layer_mask(ridge(b,a,60+k,sharp=True)),c)
        out=np.clip(grain(img),0,255).astype(np.uint8); Image.fromarray(out).save(f"out/{name}_t{i}.jpg",quality=92)
        if i==2:
            m=np.clip(fm,0,1); full=out.astype(np.float32)*(1-m[...,None])+shade*m[...,None]
            Image.fromarray(full.astype(np.uint8)).resize((360,800),Image.LANCZOS).save(f"out/{name}_thumb.jpg",quality=88)
            Image.fromarray(out).save(f"out/{name}_bg.jpg",quality=92)
    rgba=np.dstack([np.clip(grain(shade,3),0,255),fm*255]).astype(np.uint8)
    Image.fromarray(rgba,"RGBA").save(f"out/{name}_fg.png",optimize=True)

x=np.arange(W)
def peaks_fg():
    peak=0.22+0.55*np.clip(np.abs(x-560)/760,0,1)**1.25+0.03*noise1d(W,7,77)
    fy=peak*H; fm=layer_mask(fy)
    mi=Image.fromarray((fm*255).astype(np.uint8)); pines(mi,fy,24,150,330,9,(1000,1440)); pines(mi,fy,14,120,260,10,(0,240))
    fm=np.asarray(mi,np.float32)/255
    return fm, vgrad((22,24,36),(6,7,12),0.2*H,0.95*H)
scene("peaks_day_night","Peaks · Day to Night",[
 ([(0,(40,44,100)),(0.45,(200,120,150)),(0.7,(255,190,150)),(1,(255,214,170))],(380,1650,150,(255,236,214),(255,170,150)),[(0.55,0.10,(150,110,150)),(0.63,0.11,(110,80,120)),(0.72,0.11,(70,52,86))],False,False),
 ([(0,(40,110,200)),(0.5,(110,170,230)),(1,(190,222,245))],(1080,700,120,(255,255,250),(255,250,230)),[(0.55,0.10,(120,150,185)),(0.63,0.11,(84,110,145)),(0.72,0.11,(52,72,100))],False,False),
 ([(0,(28,18,56)),(0.4,(150,60,90)),(0.62,(240,120,70)),(1,(255,180,100))],(1060,1700,190,(255,220,160),(255,140,70)),[(0.55,0.10,(140,70,90)),(0.63,0.11,(96,48,70)),(0.72,0.11,(60,30,50))],False,False),
 ([(0,(6,10,28)),(0.5,(22,32,72)),(1,(60,66,110))],None,[(0.55,0.10,(48,56,100)),(0.63,0.11,(32,38,74)),(0.72,0.11,(20,24,50))],True,True),
], peaks_fg)
def lake_fg():
    fm=np.zeros((H,W),np.float32)
    mi=Image.fromarray((layer_mask(np.full(W,0.9*H))*255).astype(np.uint8)); pines(mi,np.full(W,0.92*H),26,600,1500,31,(-80,420)); pines(mi,np.full(W,0.92*H),20,500,1300,32,(1100,1520))
    return np.asarray(mi,np.float32)/255, np.broadcast_to(np.array([8,12,14],np.float32),(H,W,3)).copy()
scene("forest_day_night","Forest Lake · Day to Night",[
 ([(0,(70,60,120)),(0.5,(240,160,150)),(1,(255,220,180))],(720,1500,140,(255,240,220),(255,180,150)),[(0.62,0.08,(150,120,150)),(0.68,0.06,(100,90,120))],False,False),
 ([(0,(50,120,210)),(0.6,(140,195,240)),(1,(200,230,250))],(400,600,110,(255,255,250),(255,250,230)),[(0.62,0.08,(110,150,170)),(0.68,0.06,(70,110,120))],False,False),
 ([(0,(40,20,70)),(0.45,(200,80,90)),(0.7,(255,150,80)),(1,(255,190,120))],(720,1550,200,(255,220,150),(255,130,70)),[(0.62,0.08,(130,60,80)),(0.68,0.06,(80,40,60))],False,False),
 ([(0,(4,8,22)),(0.6,(16,28,56)),(1,(30,44,70))],None,[(0.62,0.08,(26,36,60)),(0.68,0.06,(16,24,40))],True,True),
], lake_fg)
print("ok")
