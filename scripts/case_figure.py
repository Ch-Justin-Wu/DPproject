"""Draw the three reference masks over a fixed cached Dinomaly prediction."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'reference' / 'data'
policies = ['nonzero', 'gt05', 'shared_nn']
examples = [('toy', 1), ('toy_brick', 3)]
fig, axs = plt.subplots(2, 5, figsize=(11.0, 5.15))
metadata = []
for row, (category, idx) in enumerate(examples):
    src = ARCHIVE / 'dinomaly' / category
    ref = json.loads((src / 'panels.json').read_text())['rows'][idx]
    data = np.load(src / 'panels.npz')
    heat = data['raw_maps'][idx]
    image = np.asarray(Image.fromarray(data['inputs'][idx]).resize((256,256), Image.BILINEAR))
    original = Image.open(src / ref['local_mask']).convert('L')
    indices = np.arange(256) * 392 // 256
    def geom(mask, method):
        mid = np.asarray(mask.resize((448,448),method).crop((28,28,420,420)))
        return mid[np.ix_(indices,indices)]
    gray = geom(original,Image.BILINEAR)
    masks = [gray>0, gray>127, geom(original.point(lambda x:255 if x>127 else 0),Image.NEAREST)>0]
    assert np.array_equal(masks[0], data['masks'][idx])
    with np.load(ARCHIVE/'inp'/category/'panels.npz') as other:
        assert np.array_equal(masks[1], other['masks'][idx])
        inp_heat = other['raw_maps'][idx]
    yy,xx = np.where(np.logical_or.reduce(masks))
    pad = max(8, int(max(np.ptp(yy),np.ptp(xx))*.22))
    l,r=max(0,xx.min()-pad),min(256,xx.max()+pad+1)
    t,b=max(0,yy.min()-pad),min(256,yy.max()+pad+1)
    colors = {'cmap':'inferno','vmin':float(heat.min()),'vmax':float(heat.max())}
    for j,ax in enumerate(axs[row]):
        if j==0: ax.imshow(image)
        else: ax.imshow(heat,**colors)
        if j<2:
            ax.add_patch(Rectangle((l,t),r-l,b-t,fill=False,edgecolor='#52d9dd',lw=1.2))
        else:
            mask=masks[j-2]
            ax.contour(mask.astype(float),levels=[.5], colors=['#52d9dd'],linewidths=1.15)
            ax.set_xlim(l-.5,r-.5);ax.set_ylim(b-.5,t-.5)
            ax.set_xlabel(f'{mask.sum()} px',fontsize=10)
        ax.set_xticks([]);ax.set_yticks([])
        if row==0: ax.set_title(['Input','Anomaly map','Nonzero','Threshold 0.5','Nearest neighbor'][j],fontsize=11)
    axs[row,0].set_ylabel(category.replace('_',' '),fontsize=11)
    # Use exactly the same 655-position rule as the full evaluation.
    hits = {}
    for model_name, model_heat in [('dinomaly', heat), ('inp', inp_heat)]:
        flat = model_heat.ravel()
        top = np.argpartition(flat, flat.size-655)[-655:]
        hits[model_name] = [int(m.ravel()[top].sum()) for m in masks]
    metadata.append({
        'sample_id': ref['sample_id'], 'model': 'dinomaly',
        'areas': [int(m.sum()) for m in masks], 'window_xyxy': list(map(int, [l, t, r, b])),
        'gt05_only_vs_nearest': int((masks[1] & ~masks[2]).sum()),
        'nearest_only_vs_gt05': int((masks[2] & ~masks[1]).sum()),
        'top655_hits_by_policy': hits,
    })
fig.tight_layout(pad=.5)
(ROOT/'report').mkdir(exist_ok=True)
fig.savefig(ROOT/'report/cases.png',dpi=210, bbox_inches='tight', facecolor='white')
plt.close(fig)
(ROOT/'results/case_details.json').write_text(json.dumps(metadata,indent=2))
print(metadata)
