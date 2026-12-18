"""Generate offline tables and course-ready graph. Text refers to this particular experiment."""
from pathlib import Path
import csv,base64
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,FormatStrFormatter
p=Path(__file__).resolve().parent
def read(name):
    with (p/('rho_'+name+'.csv')).open() as f:return list(csv.DictReader(f))
S={(r['dataset'],int(r['shot']),r['validation'],r['method']):r for r in read('summary')}
P={(r['dataset'],int(r['shot']),r['validation'],r['contrast']):r for r in read('contrasts')}
ds={'dtd':'DTD','caltech':'Caltech101','pets':'OxfordPets'}
def m(d,i,v='small',s=16,key='mean'):return float(S[d,s,v,i][key])
def num(d,i,v='small',s=16,key='mean'):return f'{m(d,i,v,s,key):.2f}'
def delta(d,c,v='small',s=16):
    r=P[d,s,v,c]
    return '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*[float(r[k]) for k in ('mean','lo','hi')])
def tab(head,rows):
    def tr(row,h='td'):return '<tr>'+''.join(f'<{h}>{i}</{h}>' for i in row)+'</tr>'
    return '<div class=scroll><table><thead>'+tr(head,'th')+'</thead><tbody>'+''.join(tr(r) for r in rows)+'</tbody></table></div>'
x=[0,.25,.5,.75,1,1.25,1.5,2]
names=['G','r25','r50','r75','C','r125','r150','r200']
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
'axes.spines.bottom':False,'text.color':'#19364a','xtick.color':'#486073','ytick.color':'#486073','axes.titleweight':'bold'})
fig,axs=plt.subplots(2,3,figsize=(12,6.2),sharex=True)
for j,d in enumerate(ds):
    for i,v in enumerate(['small','full']):
        ax=axs[i,j]
        ax.axvline(1,c='#8a9eab',lw=1,ls=':')
        if i==0:ax.set_title(ds[d],fontsize=13,pad=12)
        if j==0:ax.set_ylabel(('4 per class' if not i else 'Full validation')+'\nAccuracy (%)',labelpad=8,color='#19364a')
        ax.grid(axis='y',c='#d8e4ea',lw=.7)
        for suff,label,c,mk,style in [('@G','Fixed at G','#7a70a5','^','--'),('@C','Fixed at ProKeR','#ca651f','s','--'),('','Retuned per ρ','#007871','o','-')]:
            ys=[m(d,n+suff,v) for n in names]
            ax.plot(x,ys,color=c,marker=mk,ls=style,ms=4.5,lw=2 if not suff else 1.35,label=label)
        ax.set_xticks([0,.5,1,1.5,2],['0 (G)','0.5','1 (C)','1.5','2'])
        ax.tick_params(length=0,pad=6)
        ax.yaxis.set_major_locator(MultipleLocator(1 if d=='pets' and i==0 else .5))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.margins(y=.13,x=.09)
fig.text(.025,.925,'Does subtracting support predictions help?',fontsize=17,weight='bold')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.988,.964),frameon=False,ncol=3,fontsize=10)
fig.text(.5,.065,'Support residual strength ρ',ha='center',fontsize=12)
fig.text(.5,.014,'CLIP RN50  /  16-shot  /  mean over 40 paired seeds  /  panel-specific vertical scales',ha='center',fontsize=10,color='#486073')
fig.tight_layout(rect=(0,.095,1,.9),h_pad=1.5,w_pad=1.2)
fig.savefig(p/'rho_curves.png',dpi=150)
fig.savefig(p/'rho_curves.pdf',bbox_inches='tight')
plt.close(fig)
img=base64.b64encode((p/'rho_curves.png').read_bytes()).decode()
html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ProKeR 残差强度与竞争解释</title>
<style>body{background:#f1f5f7;margin:0;font:16px/1.72 "Microsoft YaHei",sans-serif;color:#19364a}main{max-width:1100px;padding:4% 6%;background:white;margin:auto}h1{font-size:clamp(25px,4vw,36px);line-height:1.3}h2{border-top:1px solid #cedbe0;margin-top:36px;padding-top:20px;font-size:22px}strong,a{color:#006d63}.scroll{overflow:auto}table{white-space:nowrap;width:100%;border-collapse:collapse;font-size:14px}td,th{padding:8px;text-align:right;border-bottom:1px solid #dfe8ec}td:first-child,th:first-child{text-align:left}th{background:#19364a;color:white}tr:nth-child(even){background:#f3f8fa}.key{background:#e6f5f1;padding:15px;border-left:4px solid #007871}small{color:#486073}img{width:100%}summary{color:#007871;cursor:pointer;font-weight:bold;margin:15px 0}p{margin:12px 0} @media print{main{padding:0}body{background:white;font-size:11pt}tr,img,h2{break-inside:avoid}h2{break-after:avoid}td,th{font-size:8pt;padding:4px}}</style><main>
<small>CSCI 567　/　CLIP RN50　/　新种子 46–85　/　配对消融</small>
<h1>ProKeR 必须减去支持集上的 CLIP 预测吗？</h1>
<p class=key><strong>三组 16-shot 主检验都允许去掉这一项。</strong> 保留查询端 CLIP 并用标签做全局核岭回归，在 DTD 和 Caltech101 上保留了相对局部方法的提升。在 OxfordPets 上，两种全局方法都没有取得这样的提升。仅凭一个机制无法同时预测全部现象。</p>
<p>原论文第 3.5 节提出，围绕 CLIP 预测器的全局近端正则化有助于保存先验知识、减少过拟合。本项目检验一个更强的可检验命题，即这种特定修正对成绩有实质且不可替代的贡献。论文没有承诺删除该项必定损失 1 个百分点。1 个百分点是本项目在运行前选定的实际容忍度。</p>
<h2>01　拆开支持集修正与查询端先验</h2>
<p class=key>得分 = q F(x) + k (K + λI)⁻¹ [Y − ρ F(S)]</p>
<p>F 为冻结 CLIP 余弦分数。S 为支持图像，Y 为独热标签，x 为待分类图像。K 表示支持图像之间的核，k 表示待分类图像与支持图像的核。q = 1 时，ρ = 0 对应 G，ρ = 1 对应原始 ProKeR（C）。T 用局部标签加权替代全局求解。M 先按 G 求解，再把同类系数替换为均值，允许独立调参。M 不同于上一轮只平均目标的 D，也不同于直接降维求解的 P。</p>
<p>主结果采用 16-shot、每类 4 张验证图，各方法在各自的验证集分数上调参。准确率单位为 %，差值单位为百分点，区间为 40 个配对种子的逐项双侧 95% t 区间。表内均值和差值分别用未舍入数计算。</p>''']
html.append(tab(['数据集','零样本','T','M','G','C','G − C 及区间','G 与 C 异判率 %'],[[ds[d],num(d,'G',key='zero')]+[num(d,i) for i in ['T','M','G','C']]+[delta(d,'G-C'),num(d,'G',key='vs_C')] for d in ds]))
html.append('<p>异判率为 G 和 C 对同一张测试图给出不同标签的比例。即使平均准确率接近，两个预测器也可能纠正不同的错误。</p>')
def pv(a):return '&lt;0.001' if float(a)<.001 else f'{float(a):.3f}'
html.append(tab(['数据集','配对检验','阈值','均值与区间','Holm 校正 p','通过'],[[ds[d],name,'&gt; '+str(P[d,16,'small',c]['threshold']),delta(d,c),pv(P[d,16,'small',c]['holm']),'是' if float(P[d,16,'small',c]['holm'])<.05 else '否'] for d in ds for c,name in [('G-C','G − C 非劣'),('G-T','G − T 优势'),('G-M','G − M 优势')]]))
html.append('<p>9 项单侧检验共用 Holm 校正。非劣只排查超过给定容忍度的损失，不代表两者相同或 G 必然更好。后续曲线和其余差值均为探索分析。</p>')
html.append('<h2>02　连续改变支持集残差强度</h2><img alt="三数据集两种验证预算的残差强度曲线" src="data:image/png;base64,'+img+'">')
html.append('<p>横轴只改变支持集 CLIP 预测的系数。每个点都保留查询端 CLIP。绿线为各档独立调参，橙线和紫线分别固定为 C 和 G 的参数。上排为每类 4 张验证图，下排用完整验证集。各面板纵轴刻度不同。连线只连接测量点。</p><p>DTD 和 Caltech101 在固定 C 参数时，从 ρ = 0 到 2 的准确率逐步下降。在 OxfordPets 上，用完整验证集独立调参后，ρ = 1 的表现略好于 0。完整验证集增加了标注预算，不能据此为主实验重新选参数。</p>')
html.append(tab(['数据集','验证集','固定 C 的 G − C','固定 G 的 G − C','独立调参 G − C','独立调参 C − T'],[[ds[d],label]+[delta(d,c,v) for c in ['G@C-C','G-C@G','G-C','C-T']] for d in ds for v,label in [('small','小'),('full','完整')]]))
html.append('<h2>03　查询端 CLIP 与泛化</h2><p>KRR 与 N 关闭查询端 CLIP 加分，ρ 分别为 0 和 1，视觉特征保持不变。下表各方法独立选参，改错率的分母仅包含零样本 CLIP 原本预测正确的图像。训练差距为支持集准确率减测试准确率，只作为过拟合的间接指标。</p>')
html.append(tab(['数据集','方法','准确率 %','原本正确却改错 %','训练差距'],[[ds[d],i,num(d,i),num(d,i,key='lost'),num(d,i,key='gap')] for d in ds for i in ['KRR','N','T','G','C']]))
html.append(tab(['数据集','G − KRR','C − N','固定 C 参数的 G − KRR','固定 C 参数的 C − N'],[[ds[d]]+[delta(d,c) for c in ['G-KRR','C-N','G@C-KRR@C','C-N@C']] for d in ds]))
html.append('<p>保留查询端分数能在 OxfordPets 明显改善表现。C 优于普通 KRR 不能单独证明支持集残差带来优势，因为这两者同时改变了 q 和 ρ。固定其他项再比较 G 与 C 的解释更直接。</p>')
html.append('<h2>04　跨 shot 检查与解释边界</h2>')
html.append(tab(['数据集','shot','小验证 G − C','小验证 G − T','小验证 G − M','完整验证 G − C'],[[ds[d],s]+[delta(d,c,'small',s) for c in ['G-C','G-T','G-M']]+[delta(d,'G-C','full',s)] for d in ds for s in [4,8,16]]))
html.append('''<p><strong>原论文可以解释</strong>保留 CLIP 的价值及全局方法在一些设置下的优势。但现有对照显示，单靠标签求解加查询端 CLIP 也能取得接近的成绩。将全部提升归于特定近端形式的说法缺少独占证据。</p>
<p><strong>替代解释可以解释</strong>为何去掉支持集残差仍保留性能，以及为何同类样本可以共用训练目标，却在某些数据集上需要不同的求解系数。它没有单独预测 OxfordPets 上局部方法的优势或扩大验证集后的变化。M 改变系数也改变了输出尺度，对其损失不能作唯一因果解释。</p>
<p>两种方法共享 CLIP、核矩阵和岭正则化。统计对照区分特定残差项对准确率的必要性，不能排除二者具有共同的正则化效应。训练差距或准确率都不能直接测量 RKHS 距离。替代解释来自前两轮观察，新种子检验抽样稳定性。测试集重复使用，数据集与骨干的外部泛化仍待检验。</p>''')
checks=read('checks');aud=read('audit')
html.append(f'<h2>05　复核与复现</h2><p>三个数据集 × 三档 shot × 40 个新种子，共 360 次配对抽样。每次 35 个条件 × 2 种验证预算，含端点重复对照，合计 25,200 行。推断单位为种子。种子 6 用于旧结果比对，{len(checks)} 项中正确数相同的有 {sum(int(a["diff"])==0 for a in checks)} 项。种子 46 的 {len(aud)} 项用独立 CPU 双精度实现复算，正确数相同的有 {sum(int(a["difference"])==0 for a in aud)} 项，最大相差 {max(abs(int(a["difference"])) for a in aud)} 张。统计使用 GPU 单精度结果。</p>')
html.append('<p>固定 RBF 核与 7 × 8 网格，按验证正确数选首个最大值。完整验证集和小验证集分别选参。ρ 曲线各点均报告，不用测试分数决定参数。原论文见 <a href="https://arxiv.org/pdf/2501.11175">Bendou 等，CVPR 2025，式（13）至（14）</a>。同目录 rho_protocol.md、rho_scores.csv 与 rho_contrasts.csv 提供计划和明细。</p></main></html>')
(p/'ProKeR_rho.html').write_text('\n'.join(html),encoding='utf-8')
