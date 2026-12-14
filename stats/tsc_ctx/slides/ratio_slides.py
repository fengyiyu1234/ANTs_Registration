"""Slides 6 and 9: Ratio row = mean FF proportion / mean FW proportion (text, aria-label, fill)."""
import re,sys,numpy as np,pandas as pd
sys.path.insert(0,'Y:/Fengyi/Registration_ants')
from stats import plot_style as ps
src,out=sys.argv[1:]; T=pd.read_csv('X:/Fengyi/TSC/stats/1213_01_tsc_ctx/tests.csv')
T=T[(T.analysis=='4ch')&(T.variant=='main')&(T.scheme=='pooled')&(T.metric=='fraction')].set_index(['region','cls'])
CM=ps.diverging_cmap(); hx=lambda r:"#%02x%02x%02x"%tuple(int(round(255*c)) for c in CM(float(np.clip((np.log2(r)+1.5)/3,0,1)))[:3])
N={'Astro':'astro','Oligo':'oligo','Double positive':'progenitor','Double-negative glia':'glia_neg','Non-glia':'non_glia'}
SH={'CTXpl':'','Isocortex':'Iso ','OLF':'OLF ','HPF':'HPF '}
for f,regs in (('ctx',['CTXpl']),('regions-map',['Isocortex','OLF','HPF'])):
    t=open(f'{src}/{f}.html',encoding='utf8',newline='').read(); pos=0; n=0
    for name,cls in N.items():
        i=t.index(f'aria-label="Atlas map, {name}, Proportion:',pos); j=t.index('</svg>',i); e=min([x for x in (t.find('<svg',j),t.find('</section>',j)) if x>0])
        svg,txt=t[i:j],t[j:e]
        for g in regs:
            r=T.loc[(g,cls)]; new=r.mean_case/r.mean_control; a,b=f'{r.ratio:.2f}×',f'{new:.2f}×'
            assert svg.count(f'{g} {a}')==1 and svg.count(f'fill="{hx(r.ratio)}"')>=1,(name,g,a,hx(r.ratio))
            svg=svg.replace(f'{g} {a}',f'{g} @{b}')
            # regions are drawn in the order of the label
            assert txt.count(f'>{SH[g]}{a}')==1,(name,g); txt=txt.replace(f'>{SH[g]}{a}',f'>{SH[g]}{b}'); n+=1
        svg=svg.replace('@','')
        fills=[hx(T.loc[(g,cls)].ratio) for g in regs]; news=[hx(T.loc[(g,cls)].mean_case/T.loc[(g,cls)].mean_control) for g in regs]
        k=0
        def sub(m):
            global k
            if k<len(fills) and m.group(1)==fills[k]: k+=1; return f'fill="{news[k-1]}"'
            return m.group(0)
        svg=re.sub(r'fill="(#[0-9a-f]{6})"',sub,svg); assert k==len(fills)
        t=t[:i]+svg+txt+t[e:]; pos=i+10
    R=[('Ratio: proportion of MADM cells, odds ratio; none passes correction.','Ratio: FF / FW of the mean proportion of MADM cells; none passes correction.'),('show the proportion of MADM cells as an odds ratio (5 tests','show the mean FF proportion of MADM cells divided by the mean FW proportion (5 tests')] if f=='ctx' else [('of MADM cells, odds ratio','of MADM cells'),('Proportion is a ratio of odds; number','Ratio is the mean FF proportion divided by the mean FW proportion; number')]
    for a,b in R: assert t.count(a)==1,a; t=t.replace(a,b)
    assert 'odds' not in t; open(f'{out}/{f}.html','w',encoding='utf8',newline='').write(t); print(f,n)
