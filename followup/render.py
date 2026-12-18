"""Build a standalone report from measured data. No external services required."""
import csv,base64
from pathlib import Path
from statistics import mean
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from html import escape
p=Path(__file__).resolve().parent
def read(n):
    with (p/(n+'.csv')).open() as f:return list(csv.DictReader(f))
names={'dtd':'DTD','pets':'OxfordPets','caltech':'Caltech101'}
ds=list(names)
S={(r['dataset'],int(r['shot']),r['method']):r for r in read('summary')}
C={(r['dataset'],int(r['shot']),r['contrast']):r for r in read('contrasts')}
H={(r['dataset'],int(r['shot'])):r for r in read('diagnostics')}
P={(r['dataset'],r['validation'],r['grid'],r['contrast']):r for r in read('compression_contrasts')}
raw=read('compression_scores')
def val(d,m,shot=16,key='mean'):return float(S[d,shot,m][key])
def interval(r):
    a,b,c=[float(r[k]) for k in ('mean','lo','hi')]
    return f'{a:+.2f} [{b:+.2f}, {c:+.2f}]'
def comp(d,m,v='small',g='original'):
    return mean(float(r['acc']) for r in raw if (r['dataset'],r['method'],r['validation'],r['grid'])==(d,m,v,g))
def table(headers,rows):
    def tr(items,typ='td'):return '<tr>'+''.join(f'<{typ}>{escape(str(v))}</{typ}>' for v in items)+'</tr>'
    return '<div class="wrap"><table><thead>'+tr(headers,'th')+'</thead><tbody>'+''.join(tr(row) for row in rows)+'</tbody></table></div>'
mpl.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                      'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#162e42',
                      'xtick.color':'#415569','ytick.color':'#162e42','axes.titleweight':'bold'})
fig,axes=plt.subplots(1,3,figsize=(12.5,4.2),sharey=True)
for ax,d in zip(axes,ds):
    ax.axvspan(-1,1,color='#edf2f5')
    ax.axvline(0,lw=1,c='#748294')
    for i,m in enumerate(['C-T','C-A','D-B','C-D_at_C','C-E','B-F']):
        r=C[d,16,m]
        center=float(r['mean'])
        ax.errorbar(center,5-i,xerr=float(r['hi'])-center,color='#007d76' if i<3 else '#bc632c',
                    fmt='o',ms=6,capsize=3,lw=1.7)
    ax.set_yticks(list(range(5,-1,-1)),['ProKeR − Tip','Global − local · sample','Global − local · class',
               'Sample − class · fixed','Original − within-class shuffle','Original − confusion shuffle'])
    ax.set_xlim(-3.5,7.7)
    ax.set_xticks([-3,-1,0,1,3,5,7])
    ax.set_ylim(-.6,5.6)
    ax.set_title(names[d],pad=12)
    ax.grid(axis='y',color='#d4dee5',lw=.6)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
fig.text(.02,.945,'What changes 16-shot accuracy?',fontsize=16,weight='bold')
fig.text(.02,.035,'Paired differences in percentage points  /  95% t intervals across 20 seeds  /  shaded reference band: ±1 pp',fontsize=10)
fig.tight_layout(rect=(0,.075,1,.9))
fig.savefig(p/'mechanisms.png',dpi=160)
plt.close(fig)
img=base64.b64encode((p/'mechanisms.png').read_bytes()).decode()
html=['''<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ProKeR 的增益从哪里来？</title>
<style>
body{font:16px/1.75 "Microsoft YaHei",system-ui,sans-serif;color:#18344a;background:#f3f6f7;margin:0} main{max-width:1010px;margin:auto;background:white;padding:5% 6%}
h1{font-size:clamp(28px,4vw,43px);line-height:1.25;margin:10px 0 18px;letter-spacing:-.04em}h2{margin-top:2em;padding-top:1em;border-top:2px solid #cbdadd;line-height:1.45;font-size:23px}h3{font-size:18px;margin-bottom:6px}
strong,b,a,summary{color:#006f69}i{color:#a45123;font-style:normal} .meta,small{color:#486075;font-size:14px}
.lead{font-size:18px;background:#e7f4f1;padding:16px 20px;border-left:4px solid #00776b}
.wrap{overflow-x:auto;margin:14px 0}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:8px 10px;text-align:right;border-bottom:1px solid #dee7e7}th{background:#17394d;color:white}tr:nth-child(even){background:#f4f8f9}tr:hover td{background:#e1f2ee}th:first-child,td:first-child{text-align:left}
img{width:100%;margin:1em 0 0}summary{cursor:pointer;font-weight:bold;padding:12px 0}
code{font-family:Consolas,monospace;font-size:.94em;overflow-wrap:anywhere} .formula{background:#f1f5f7;padding:10px 14px}p{margin:10px 0} @media print{body{background:white;font-size:11pt}main{padding:0}table{font-size:9pt}h2,h3{break-after:avoid}.wrap,img,tr{break-inside:avoid}.wrap{overflow:visible}details{display:block}}
</style><main>
<div class=meta>USC · CSCI 567　 /　CLIP RN50　 /　配对消融与复核</div>
<h1>ProKeR 的增益从哪里来？</h1>
<div class=lead><b>样本级残差可以简化，但样本之间的核关系仍然有用。</b> 在 DTD 和 Caltech101 的 16-shot 实验中，保留全局求解、把每张图的残差换成类别均值，准确率基本不变。进一步把求解也压缩到类别层面，准确率就会下降。OxfordPets 的主要问题是如何保留已有的 CLIP 能力。</div>
<p>本轮用 20 个新种子检验原假设，另用 20 个新种子做 16-shot 机制实验。两轮使用同一批测试图片，不能当作两个独立外部测试集。下文准确率单位为 %，差值单位为百分点，区间均为种子配对差值的 95% t 区间，除非另有标注。</p>
<h2>01　论文的全局求解有用吗？</h2>
<p>论文第 3.5 节和式（13）–（14）提出用 CLIP 作为先验，在 RKHS 中学习全局修正。表 2 给出 11 个数据集上的平均表现。本实验检验这种解释在三个选定数据集上的预测，不重现完整排行榜。</p>
<p>下表为种子 6–25 的 16-shot 均值 ± 种子间标准差。A 与 C 使用样本残差，B 与 D 使用类别平均残差。A、B 直接按核相似度加权，C、D 则利用支持样本两两相似度求解。G 在 CLIP 分数上直接加标签核岭回归，普通 KRR 不使用 CLIP 分类分数。所有方法共享冻结的 CLIP 图像特征。</p>''']
html.append(table(['方法',*names.values()],[[label]+[f"{val(d,m):.2f} ± {val(d,m,key='sd'):.2f}" for d in ds] for m,label in [('Z','Z · 零样本 CLIP'),('T','T · Tip-Adapter'),('A','A · 局部样本残差'),('B','B · 局部类别均值'),('C','C · ProKeR'),('D','D · 全局类别均值'),('GY','G · CLIP + 标签 KRR'),('KRR','普通 KRR')]]))
html.append(f'<img src="data:image/png;base64,{img}" alt="16-shot 六组配对差值的点估计和区间"><small>前三行比较分别调参的方法。后三行固定参数，只改变残差。灰色带表示 ±1 个百分点的参考范围。精确区间见下表。</small>')
def contrast_list(items):
    return table(['配对差值',*names.values()],[[label]+[interval(C[d,16,m]) for d in ds] for m,label in items])
html.append(contrast_list([('C-T','C − T'),('C-A','C − A'),('D-B','D − B'),('C-D_at_C','C − 固定 C 参数的 D'),('C-E','C − 类内残差打乱'),('B-F','B − 错误类别打乱')]))
html.append('''<p>DTD 的 C − T 在 20 个种子中全部为正，Caltech101 有 19 个为正。两者的 C − A、D − B 同样为正，均通过 45 项 Holm 校正。OxfordPets 的 C − T 均值为负，校正后 p = 0.347，不能断言 ProKeR 在这个数据集上稳定变差。</p>
<h2>02　局部类别均值能否恢复 80% 的增益？</h2>
<p class=formula>GRR = (B − T) / (C − T)　　检验量 H80 = (B − T) − 0.8 × (C − T)</p>
<p>以下只列出预先关注的 4、8、16-shot 中 C − T 至少为 1 个百分点的设置。其余五组缺少足够大的基准增益，不对比例作解释。H80 达标需要非负。</p>''')
rows=[]
for d in ds:
    for k in [4,8,16]:
        r=H[d,k]
        if r['GRR']:
            assert float(C[d,k,'H80']['holm'])<.001
            rows.append([names[d],k,f"{float(r['C_T']):+.2f}",f"{float(r['B_T']):+.2f}",f"{float(r['GRR']):.1%}",interval(C[d,k,'H80'])])
html.append(table(['数据集','shot','C − T','B − T','GRR','H80 与区间'],rows))
html.append('''<p><b>四组全部低于门槛，且 H80 的校正后 p 均小于 0.001。</b> 负的 GRR 表示 B 落后于 Tip-Adapter。现有结果不支持“局部类别残差足以解释大部分提升”。但用原 ProKeR 参数把样本残差替换成类别均值时，9 个重点配置的配对差值 90% 区间都在 ±1 个百分点内。两项结论可以同时成立。</p>
<h3>存在稳定的类别关系，是否就有用？</h3>
<p>针对每个真实类别，计算它和各错误文本类别的平均余弦分数，去掉对角线和行列整体偏移，再比较支持集与验证集的 Pearson 相关。该指标衡量分数结构的重复性，不直接测量统计偏差或误分类概率。</p>''')
html.append(table(['16-shot','分数结构相关 r','B − 打乱错误类别','全局均值 − 打乱错误类别'],[[names[d],f"{float(H[d,16]['offdiag_corr']):.3f}",interval(C[d,16,'B-F']),interval(C[d,16,'D_at_C-G_shuffle_at_C'])] for d in ds]))
html.append('''<p>支持集与验证集的分数结构高度相关，但随机置换错误类位置的影响很小。局部打乱和全局打乱在 9 个重点配置上均通过逐项 ±1 个百分点的探索性等效检查。打乱保留正确类别修正值及其余值的分布，不能排除对角线校正或整体缩放有用。</p>
<h2>03　先验保留与过拟合要分开看</h2>
<p>“改错率”以零样本 CLIP 原本答对的图片为分母，“纠错率”以原本答错的图片为分母。两者分母不同。训练减测试的准确率差为辅助指标，受支持集抽样和类别分布影响。</p>''')
html.append(table(['数据集','方法','改错率 %','纠错率 %','支持集 − 测试集','测试准确率 %'],[[names[d],label]+[f'{val(d,m,key=key):.2f}' for key in ['lost_pct','fixed_pct','gap','mean']] for d in ds for m,label in [('T','Tip'),('C','ProKeR'),('GY','G'),('KRR','KRR')]]))
html.append(contrast_list([('C-KRR','C − 独立调参 KRR'),('C-GY','C − G'),('C-GY_at_C','C − 固定 C 参数的 G'),('C_full-C','C 全验证 − 小验证'),('C_full-T_full','全验证时 C − T'),('weak-C','λ ÷ 5 相对 C'),('strong-C','λ × 5 相对 C')]))
html.append('''<p>在 OxfordPets 上，ProKeR 相比普通 KRR 保留了更多 CLIP 原有正确预测，但相较 Tip-Adapter，纠正更多错误也引入更多新错。改用完整验证集后，ProKeR 与 Tip 的差距收窄。DTD、Caltech101 的全局方法也改错了更多原本正确的图片，收益来自更强的纠错能力。仅 DTD 的 C 相对 T 缩小了 16-shot 训练与测试差距。因而没有充分证据将全部提升归因于减少过拟合。</p>
<h2>04　把全局求解也压缩到类别层面</h2>
<p>第二批种子 26–45 只做 16-shot。设 Y 为支持集独热标签，R = Y − F(S)，U = Y / √s，s 为每类样本数。M = UUᵀR 将每行替换为同类残差均值。K 是支持集核矩阵，k 是查询与支持集的核，F 是零样本分数。</p>
<div class=formula>D = F(q) + k(K + λI)⁻¹M<br>P = F(q) + kU(UᵀKU + λI)⁻¹UᵀR<br>G = F(q) + k(K + λI)⁻¹Y</div>
<p>D 和 P 都用类别平均目标。D 允许每个支持样本有自己的系数，P 强制同类系数相同。P 将线性系统的维数缩小至 1/16，仍需处理原始样本核；这里没有测量端到端加速。下表为原始网格、每类四张验证图、分别调参的结果。</p>''')
html.append(table(['数据集','B','P','D','C','G','P − D 与区间','G − C 与区间'],[[names[d]]+[f'{comp(d,m):.2f}' for m in ['B','P','D','C','GY']]+[interval(P[d,'small','original',m]) for m in ['P-D','GY-C']] for d in ds]))
html.append('''<p>在 DTD 和 Caltech101 上，P 比 B 好，但仍落后于 D。即使给定类别均值目标，允许系数随具体样本变化也有价值。G 没有减去 F(S)，依然能达到或超过 C，说明在这些设置下，近端残差形式不是产生增益的必要条件。两者都使用 F(q)，所以不能推断 CLIP 先验没有价值。OxfordPets 的排序对验证规模敏感。</p>''')
html.append(table(['16-shot · C − T','小验证 / 原网格','小验证 / 扩大网格','全验证 / 原网格','全验证 / 扩大网格'],[[names[d]]+[f"{float(P[d,v,g,'C-T']['mean']):+.2f}" for v in ['small','full'] for g in ['original','wide']] for d in ds]))
html.append('''<p>OxfordPets 上，扩大网格后小验证集下的差距仍约为 −1.6 个百分点，而只扩大验证集就接近零。额外的验证标签会改变实验预算，因此全验证结果仅用于诊断。</p>
<h2>05　全部结果与复现边界</h2>
<details open><summary>主实验各方法 Top-1 均值（%），种子 6–25</summary>''')
html.append('<p>E 在同一类别内打乱样本残差，沿用 C 的参数。F 在每类均值内打乱错误类别对应的列，沿用 B 的参数。GY 即上文的 G。每轮打乱均在同一个种子内重复 10 次再取平均。</p>')
methods=['Z','T','A','B','C','D','E','F','GY','KRR']
html.append(table(['数据集','shot']+methods,[[names[d],s]+[f'{val(d,m,s):.2f}' for m in methods] for d in ds for s in [1,2,4,8,16]]))
html.append('''</details><details><summary>主检验的 Holm 校正结果</summary>''')
html.append(table(['数据集','shot','对比','均值及 95% 区间','校正后 p'],[[names[d],k,m,interval(r),f"{float(r['holm']):.3g}"] for (d,k,m),r in C.items() if r['holm']]))
html.append('''</details>
<p>种子 1–5 的 600 条旧记录逐项复现，最大绝对差为零。新主实验覆盖 300 组抽样，每组 29 个评分条件，共 8,700 条记录。三种打乱各重复十次，先在种子内平均。第二批 60 组抽样共 2,160 条记录。用 CPU 双精度独立复算 48 项，46 项答对张数相同，另两项各差一张，分别为 OxfordPets 的固定参数 P 和 Caltech101 的 D，两个查询的前两名分数差均小于 0.00005；保留原定 GPU FP32 结果。</p>
<p>冻结 CLIP RN50，归一化余弦分数，确定性中心裁剪，RBF 核。每个种子使用相同的支持集和验证集比较各方法；主验证集每类 min(shot,4) 张。β 搜索 0.5、1、2、4、8、16、32，α 或 λ 搜索 0.001、0.003、0.01、0.03、0.1、0.3、1、3。扩展网格另加 β 为 0.125、0.25、64，α 或 λ 为 10、30、100。并列取网格第一项。Caltech101 的 CoOp 子集实际为 100 类。</p>
<p>五项主对比 × 三个数据集 × 三档 shot 进行 Holm 校正。其余区间和等效分析为探索性，未同时校正。原测试集已使用过，本轮只评估对新抽样的稳定性；不能证明跨数据集、跨骨干的普遍因果机制。类别投影是本项目追加的对照，未验证文献新颖性。</p>
<p class=meta>论文依据　Bendou et al., CVPR 2025，<a href="https://arxiv.org/pdf/2501.11175">ProKeR</a>，§3.5、式（13）–（14）、表 2 及附录 B。实验脚本、逐种子数据、数值复核见同目录。</p></main></html>''')
(p/'ProKeR_analysis.html').write_text('\n'.join(html),encoding='utf-8')
