import sys,re
CODE="X:/Fengyi/TSC/stats/1213_04_tsc_report/code/"
src0=open(CODE+"slides.py",encoding="utf8").read().split("# 2 classes ---")[0]
src0=src0[:src0.index('SL.append(("cover"')]
sys.argv=[CODE+"slides.py","nroot","x"]; __file__=CODE+"slides.py"; exec(src0)
T0=pd.read_csv(S+"1213_01_tsc_ctx/tests.csv"); T0=T0[(T0.analysis=="tf")&(T0.variant=="main")]
V0=pd.read_csv(S+"1213_01_tsc_ctx/per_sample_values.csv"); V0=V0[(V0.analysis=="tf")&(V0.variant=="main")]
K=[("Sox9_only","count","Sox9 only","Olig2−"),("Olig2_only","count","Olig2 only","Sox9−"),("Sox9_Olig2","count","Sox9 + Olig2","co-expressing")]
def u(v): return f"{v/1e6:.2f}M" if v>=1e6 else f"{v/1e3:.0f}k" if v>=1e5 else f"{v/1e3:.1f}k"
def pc(v): return f"{v:.1f}%"
def pan(r,kk,W,H):
    c,m,h,s=kk; return panel_(sub(V0,metric=m,region=r,cls=c),one(T0,metric=m,region=r,cls=c),W,H,f"{REG[r]}, {h} nuclei",scale=1 if m=="count" else 100,unit=u if m=="count" else pc)
hdr="".join(f'<div class="ch"><h3>{h}</h3><p>{s}</p></div>' for _,_,h,s in K)
KEY2=KEY.replace("log2(FF / FW)&#160;&#160; −1.5","FF / FW&#160;&#160; ≤0.35×").replace("<p>+1.5</p>","<p>≥2.83×</p>"); assert "log2" not in KEY2
def mp(kk):
    t=one(T0,metric=kk[1],region="CTXpl",cls=kk[0]); x=mapsvg(MID,{"CTXpl":t},BOX2,180,f"{kk[2]}",5)
    return '<div class="mc">'+re.sub(r'(aria-label="[^"]*?CTXpl) log2 [^"]*"',lambda m:f'{m.group(1)} {t.ratio:.2f}×"',x)+"</div>"
def sl(id,title,cap,foot,main,n,notes): return f'<section id="{id}" class="s">\n<h2>{title}</h2>\n<p class="cap">{cap}</p>\n{main}\n<p class="foot">{foot}</p>\n<p class="num">{n}</p>\n<aside>{notes}</aside>\n</section>\n'
G3='style="grid-template-columns:420px 420px 420px;column-gap:120px;justify-content:center"'
A=f'<div class="g5" {G3}>'+hdr+f'</div><div class="g5" {G3}>'+"".join(pan("CTXpl",x,320,220) for x in K)+f'</div><div class="g5" {G3}>'+"".join(map(mp,K))+"</div>"+KEY2
a=sl("nuclei","All nuclei, regardless of MADM: Sox9-only nuclei are higher in FF",
 "Cortical plate. Sox9-only nuclei are 1.91× in FF; Olig2-only (1.38×) and co-expressing nuclei (1.05×) do not differ significantly.",
 "Nuclei per hemisphere, 5 vs 5; bars: mean ± SD; dots: animals. ×: FF / FW, geometric means. p_adj: 3 tests.",A,15,
 "Every detected Sox9 or Olig2 nucleus in the cortical plate, with or without GFP / RFP. Co-expressing: one Sox9 and one Olig2 nucleus paired by the detector as the same nucleus, counted once. 4-channel samples only. The FF cortical plate is also 1.66× larger. Source: run 1213_01_tsc_ctx.")
G4='style="grid-template-columns:240px 340px 340px 340px;column-gap:90px;justify-content:center"'
B=f'<div class="g5" {G4}><p></p>'+hdr+"</div>"+"".join(f'<div class="g5" {G4}>'+rl("Hippocampal formation" if r=="HPF" else REG[r])+"".join(pan(r,x,300,126) for x in K)+"</div>" for r in R3)
b=sl("nuclei-regions","All nuclei by region: Sox9-only higher in isocortex and hippocampus",
 "Olig2-only nuclei are also higher in hippocampus (1.98×). Co-expressing nuclei do not differ significantly in any region.",
 "Nuclei per hemisphere, 5 vs 5; bars: mean ± SD; dots: animals. Scales differ between panels. ×: FF / FW, geometric means. p_adj: 9 tests.",B,16,
 "All detected nuclei, with or without GFP / RFP. The 9 tests (3 classes × 3 regions) are corrected together. The main and accessory olfactory bulb are excluded from olfactory areas. Source: run 1213_01_tsc_ctx.")
open("out4/nuclei.html","w",encoding="utf8",newline="").write(a); open("out4/nuclei-regions.html","w",encoding="utf8",newline="").write(b)
P="deck/project/"   # local copy of the deck files
css=open(P+"deck.css",encoding="utf8").read()
open("pn.html","w",encoding="utf8").write('<!DOCTYPE html><meta charset="utf8"><style>*{margin:0}body>section{width:1920px;height:1080px;overflow:hidden;box-sizing:border-box;position:relative}aside{display:none}'+css+"</style>"+a+b)
