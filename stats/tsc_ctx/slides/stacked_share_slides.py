import re,pandas as pd
P="deck/project/"   # local copy of the deck files
rd=lambda p:open(p,encoding="utf8",newline="").read()
def wr(n,h): open("out5/"+n,"w",encoding="utf8",newline="").write(h)
def rep(h,a,b): assert h.count(a)==1,(a,h.count(a)); return h.replace(a,b)
V=pd.read_csv("X:/Fengyi/TSC/stats/1213_01_tsc_ctx/per_sample_values.csv"); V=V[(V.analysis=="4ch")&(V.variant=="main")&(V.scheme=="pooled")&(V.metric=="fraction")]
C=[("astro","Astro","#B39DDB"),("oligo","Oligo","#E0B020"),("progenitor","Progenitor","#4DB38A"),("glia_neg","Glia, marker-neg.","#9ADBE0"),("non_glia","Non-glia","#C9D0DB")]
def share(r,g):
    d=V[(V.region==r)&(V.group==g)]; assert len(d)==25; m=d.groupby("cls")["value"].mean(); assert abs(m.sum()-1)<1e-6; return [m[c] for c,_,_ in C]
F='font-family="Inter, Arial, sans-serif" font-size="24" fill="#14263F"'
def chart(regs,W,H,bw,inner,outer,x0,names=None,lab=False):
    y0=14; o=[]; x=x0+12; alt=[]
    for v in (0,.5,1): y=y0+H*(1-v); o.append(f'<path d="M{x0-8} {y:.1f}H{x0}" stroke="#4A5568" stroke-width="2"/><text x="{x0-13}" y="{y+8:.1f}" text-anchor="end" {F}>{v:.1f}</text>' if v!=0 else f'<path d="M{x0-8} {y:.1f}H{x0}" stroke="#4A5568" stroke-width="2"/><text x="{x0-13}" y="{y+8:.1f}" text-anchor="end" {F}>0</text>')
    o.append(f'<path d="M{x0} {y0-1}V{y0+H+1}" stroke="#4A5568" stroke-width="2"/>')
    for r in regs:
        xs=x
        for g in ("FW","FF"):
            y=y0; s=share(r,g); print(r,g,[round(100*q,1) for q in s]); alt.append(f"{r} {g}: "+", ".join(f"{n} {100*q:.1f}%" for (_,n,_),q in zip(C,s)))
            for (c,n,f),q in zip(C,s):
                o.append(f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{H*q:.1f}" fill="{f}" stroke="#FBFCFE" stroke-width="1.5"/>')
                if lab and H*q>=34: o.append(f'<text x="{x+bw/2}" y="{y+H*q/2+8:.1f}" text-anchor="middle" {F}>{100*q:.1f}%</text>')
                y+=H*q
            o.append(f'<text x="{x+bw/2}" y="{y0+H+30}" text-anchor="middle" {F}>{g}</text>'); x+=bw+inner
        x-=inner
        if names: o.append(f'<path d="M{xs} {y0+H+40}H{x}" stroke="#14263F" stroke-width="2"/><text x="{(xs+x)/2}" y="{y0+H+68}" text-anchor="middle" {F}>{names[r]}</text>')
        x+=outer
    y=y0+H+(106 if names else 62)
    for c,n,f in C: o.append(f'<rect x="{x0}" y="{y-18}" width="22" height="22" fill="{f}"/><text x="{x0+32}" y="{y+1}" {F}>{n}</text>'); y+=32
    h=int(y-20); assert x-outer<=W,(x,W)
    return f'<svg width="{W}" height="{h}" viewBox="0 0 {W} {h}" aria-label="Stacked bars, mean share of MADM cells. {"; ".join(alt)}">{"".join(o)}</svg>'
def right(left,top,W,svg): return f'<div style="position:absolute;left:{left}px;top:{top}px;width:{W}px"><h3>Share of MADM cells</h3><p style="color:#4A5568;margin-bottom:8px">group mean</p>{svg}</div>\n'
untr=lambda s:re.sub(r' style="transform:translate\([^"]*"',"",s).replace(";transform:translate(0, 88px)","")
SVG=r'<svg.*?</svg>'
# slide 4
h=rd(P+"slides/ctx.html"); i=h.index('<div class="g5 w5">'); j=h.index('<div class="key pinkey"'); mid=h[i:j]
hd,bars=re.match(r'(<div class="g5 w5">.*?)(<div class="g5 w5"><div class="panel">.*?)(?=<h3 class="pin")',mid,re.S).groups()
ch=re.findall(r'<div class="ch">.*?</div>',untr(hd),re.S); pn=re.findall(r'<div class="panel">.*?</div></div>',untr(bars),re.S); assert len(ch)==len(pn)==5
pn=[x.replace('<svg width="260" height="180"','<svg width="228" height="180"').replace('viewBox="0 0 260 180"','viewBox="0 0 260 180" preserveAspectRatio="none"') if 0 else x.replace('<svg width="260" height="180"','<svg width="234" height="162"') for x in pn]
mp=re.findall(r'<svg class="pin".*?</svg>',mid[len(hd+bars):],re.S); assert len(mp)==10; rv=re.findall(r'<p class="pin"[^>]*>([^<]*)</p>',mid); assert len(rv)==5
mp=[re.sub(r' id="[^"]*"',"",re.sub(r' style="left:[^"]*"',"",x.replace('<svg class="pin"','<svg'))) for x in mp]
G='style="grid-template-columns:98px 240px 240px 240px 240px 240px;column-gap:6px;margin-bottom:%dpx"'
cell=lambda s,t="":f'<div class="mp" style="padding-left:62px">{s}'+(f"<p>{t}</p>" if t else "")+"</div>"
L=(f'<div style="position:absolute;left:128px;top:172px;width:1328px"><div class="g5" {G%20}><p></p>'+"".join(ch)+f'</div><div class="g5" {G%22}><p></p>'+"".join(pn)+f'</div><div class="g5" {G%16}><h3 style="font-size:26px">Number</h3>'+"".join(map(cell,mp[:5]))
  +f'</div><div class="g5" {G%0}><h3 style="font-size:26px">Ratio</h3>'+"".join(cell(a,b) for a,b in zip(mp[5:],rv))+"</div></div>\n")
h=h[:i]+L+right(1492,172,300,chart(["CTXpl"],300,480,100,16,0,52,lab=True))+h[j:]
h=rep(h,'<div class="key pinkey" style="top:914px">','<div class="key pinkey" style="top:914px;width:1328px">')
h=rep(h,"colour is one value for the whole cortical plate.","colour is one value for the whole cortical plate. Stacked bars: mean over 5 animals of each class as % of MADM cells; the five classes add up to 100%.")
wr("ctx.html",h)
# slide 7
h=rd(P+"slides/regions-map.html"); i=h.index('<div class="g5">'); j=h.index('<p class="foot">'); mid=untr(h[i:j]); rows=re.split(r'(?=<div class="g5">|<div class="key">)',mid)[1:]; assert len(rows)==4
G='<div class="g5" style="grid-template-columns:130px 232px 232px 232px 232px 232px;column-gap:0px;margin-bottom:%dpx">'
rows=[re.sub(r'<svg width="139" height="186"','<svg width="97" height="130"',x) for x in rows]
L='<div style="position:absolute;left:128px;top:172px;width:1290px">'+"".join(x.replace('<div class="g5">',G%m) for x,m in zip(rows[:3],(48,70,64)))+rows[3].replace('<div class="key">','<div class="key" style="justify-content:flex-start">')+"</div>\n"
L=L.replace('class="mp"','class="mp" style="gap:4px"').replace('class="vs"','class="vs" style="gap:8px"')
h=h[:i]+L+right(1440,172,352,chart(["Isocortex","OLF","HPF"],352,470,40,4,18,52,names={"Isocortex":"Iso","OLF":"OLF","HPF":"HPF"}))+h[j:]
h=rep(h,"Share is a ratio of odds; number and density are ratios of geometric means.","Share is a ratio of odds; number is a ratio of geometric means. Stacked bars: mean over 5 animals of each class as % of MADM cells in that region.")
wr("regions-map.html",h)
# density out, nuclei in
h=rd(P+"slides/tests.html"); h=rep(h,"Share of MADM cells and density are checked alongside.","Share of MADM cells is checked alongside."); h=rep(h," Density is a supporting readout.",""); wr("tests.html",h)
h=rd(P+"slides/summary.html"); h=rep(h,'<th style="width:16%">Density passed</th>',""); h,k=re.subn(r"(<td>\d+ of \d+</td>)<td>0 of \d+</td></tr>",r"\1</tr>",h); assert k==5
h=rep(h,'<th style="width:22%">','<th style="width:25%">'); h=rep(h,'<th style="width:33%">','<th style="width:45%">'); h=rep(h,'<th style="width:13%">','<th style="width:14%">')
h=rep(h,"</tr></table>","</tr><tr><td>All nuclei, cortical plate</td><td>1 of 3</td><td>Sox9-only 1.91×, p_adj 0.010</td><td>–</td></tr><tr><td>All nuclei, three regions</td><td>3 of 9</td><td>Sox9-only in isocortex 2.10× and hippocampus 1.81×; Olig2-only in hippocampus 1.98×</td><td>–</td></tr></table>")
h=rep(h,"A change in cell composition, a change in density, or an effect","A change in cell composition, or an effect"); h=rep(h,"colours merged unless stated.</p>","colours merged unless stated. All nuclei: with or without MADM label, number only.</p>"); h=rep(h,"on the previous slide","on slide 14"); wr("summary.html",h)
wr("deck.json",rep(rd(P+"deck.json"),"Appendix: density, share and number tables.","Appendix: number tables."))
import glob
for f in glob.glob("out5/*"): assert "ensity" not in rd(f),f
