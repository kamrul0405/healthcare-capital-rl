"""Regional trajectory detail for the discussion, from base-price quarter summaries."""
from study import dest, export, ci, plt, np, csv, teal, purple, muted, grey

with (dest/"quarterly.csv").open() as f:
    data=list(csv.DictReader(f))
fig,ax=plt.subplots(figsize=(3.25,1.86))
q=np.arange(1,21)
ax.grid(axis="y",lw=.5,color=grey)
for method,colour,style,text in [("w0",purple,"--","PPO 0"),("w0.25",teal,"-","PPO 0.25"),
                                  ("worst",muted,":","Lowest first")]:
    z=np.array([float(r["access_C"]) for r in data if r["method"]==method]).reshape(-1,20)
    if len(z)>1:
        m,l,h=ci(z)
        ax.fill_between(q,l,h,alpha=.16,color=colour,lw=0)
    else:
        m=z[0]
    ax.plot(q,m,style,lw=1.45,color=colour,label=text)
    print(method,m[0],m[-1])
ax.legend(frameon=False,fontsize=6.75,loc="lower center",ncol=3,bbox_to_anchor=(.5,1),columnspacing=1.1,handlelength=1.55,handletextpad=.5)
ax.set(xlim=(1,20),xticks=[1,5,10,15,20],xlabel="Service quarter",ylabel="Region C served (%)")
export(fig,"trajectory")
