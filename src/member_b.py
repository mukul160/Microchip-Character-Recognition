"""Member B: outline extraction and width-guided separation of touching characters.

Coordinates refer to the Task 3 ROI, not the full photograph. Recognition is
left to Task 7: the segmentation algorithm does not use the reference string.

Two text lines are supported (``--line``). ``HD44780A00`` (default) is the line
required by Tasks 3-6 and writes ``data/processed/task6/``. ``7M2`` applies the
same, unchanged algorithm to the upper line (crops made in notebooks/tasks_1_4.ipynb)
and writes ``data/processed/task6_7M2/``, so that Task 7 can also be run on it.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "HD44780A00"  # display/manual verification only; never used by segment()

# Per text line: Task 4 binary and Task 3 smoothed crop (in data/processed/), output
# folder, ROI origin (x, y) in the full image, and the reference string (manual check only).
LINES = {
    "HD44780A00": dict(inputs=("T4_binary_otsu107.png", "T3_sub_smooth5.png"),
                       out="data/processed/task6", roi_origin=[45, 205], reference="HD44780A00"),
    "7M2": dict(inputs=("T4_binary_7M2.png", "T3_sub_7M2_smooth5.png"),
                out="data/processed/task6_7M2", roi_origin=[280, 40], reference="7M2"),
}

def load_inputs(root=ROOT, line="HD44780A00"):
    paths = [root / "data/processed" / name for name in LINES[line]["inputs"]]
    images = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths]
    if any(im is None for im in images):
        raise FileNotFoundError("Run Tasks 1-4 first. Required files: " + str(paths))
    binary, gray = images
    if binary.shape != gray.shape or set(np.unique(binary)) - {0, 255}:
        raise ValueError("Inputs must be aligned; binary must contain only 0 and 255.")
    return binary > 0, gray

def inner_outline(mask):
    """Own 3x3 erosion, then foreground minus erosion; includes hole boundaries.

    Outside the image is background. Boundary pixels are foreground pixels
    having at least one background neighbour in their 8-neighbourhood.
    """
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, 1, constant_values=False)
    h, w = mask.shape
    eroded = np.ones_like(mask)
    for dy in range(3):
        for dx in range(3):
            eroded &= padded[dy:dy+h, dx:dx+w]
    return mask & ~eroded

def components(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    ids = sorted(range(1, n), key=lambda i: int(stats[i, cv2.CC_STAT_LEFT]))
    return labels, stats, ids

def find_seam(mask, band_fraction=0.05, centre_weight=0.2, step_weight=0.05):
    """Top-to-bottom boundary between columns, constrained near the pair midpoint.

    A boundary x assigns columns <x to the left and >=x to the right. Local
    cost is the mean occupancy of its two adjacent columns, plus a quadratic
    centre penalty. DP allows x to move by at most one pixel per row, with a
    small movement penalty. No pixels are erased by the subsequent partition.
    """
    h, w = mask.shape
    radius = max(2, round(w * band_fraction))
    centre = w / 2
    xs = np.arange(max(1, int(centre)-radius), min(w-1, int(centre)+radius)+1)
    cost = (mask[:, xs-1].astype(float) + mask[:, xs].astype(float))/2
    cost += centre_weight * ((xs-centre)/radius)**2
    dp = cost[0].copy()
    back = np.zeros(cost.shape, dtype=np.int32)
    index = np.arange(len(xs))
    for y in range(1, h):
        candidates = np.stack((np.r_[np.inf, dp[:-1]] + step_weight,
                               dp, np.r_[dp[1:], np.inf] + step_weight))
        choice = candidates.argmin(axis=0)
        back[y] = index + choice - 1
        dp = cost[y] + candidates[choice, index]
    j = int(dp.argmin())
    path = np.empty(h, dtype=np.int32)
    for y in range(h-1, -1, -1):
        path[y] = xs[j]
        j = back[y, j]
    return path

def segment(binary, band_fraction=0.05, centre_weight=0.2):
    labels, stats, ids = components(binary)
    if not ids:
        raise ValueError("Empty foreground.")
    widths = np.array([stats[i, cv2.CC_STAT_WIDTH] for i in ids])
    # Lower half estimates single-character width without using known letters.
    single_width = float(np.median(np.sort(widths)[:max(1, (len(widths)+1)//2)]))
    masks, decisions = [], []
    for i in ids:
        x, y, w, h, area = map(int, stats[i])
        local = labels[y:y+h, x:x+w] == i
        multiplicity = max(1, int(np.floor(w/single_width + 0.5)))
        if multiplicity > 2:
            raise ValueError("This baseline handles single characters and touching pairs only.")
        if multiplicity == 1:
            parts, seam = [local], None
        else:
            seam = find_seam(local, band_fraction, centre_weight)
            left = local & (np.arange(w)[None, :] < seam[:, None])
            parts = [left, local & ~left]
        for part in parts:
            if not part.any():
                raise ValueError("Empty segment; inspect the width estimate and seam band.")
            canvas = np.zeros_like(binary)
            canvas[y:y+h, x:x+w] = part
            masks.append(canvas)
        decisions.append(dict(component_id=int(i), bbox=[x,y,w,h], area=area,
                              multiplicity=multiplicity,
                              seam=None if seam is None else (seam+x).tolist()))
    # Partition check: every original foreground pixel has exactly one owner.
    ownership = np.sum(np.stack(masks), axis=0)
    if not np.array_equal(ownership, binary.astype(int)):
        raise AssertionError("Partition lost, duplicated, or added foreground pixels.")
    return masks, decisions, single_width

def seam_contacts(binary, decision, path):
    x,y,w,h = decision['bbox']
    local = binary[y:y+h, x:x+w]
    p = np.asarray(path)-x
    # Horizontal foreground adjacencies crossing the boundary (not an accuracy metric).
    return int(np.sum(local[np.arange(h), p-1] & local[np.arange(h), p]))

def export_characters(binary, gray, masks, decisions, root=ROOT, padding=8, line="HD44780A00"):
    cfg = LINES[line]
    reference = cfg["reference"]
    out_rel = cfg["out"]
    out = root / out_rel
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, mask in enumerate(masks, 1):
        ys,xs = np.nonzero(mask)
        x,y = int(xs.min()),int(ys.min())
        w,h = int(xs.max()-x+1),int(ys.max()-y+1)
        tight = mask[y:y+h,x:x+w]
        b = np.pad(tight.astype(np.uint8)*255, padding)
        # Gray foreground retains source intensities only on assigned foreground.
        # This is explicitly masked grayscale, not the unmodified original crop.
        g = np.pad(np.where(tight, gray[y:y+h,x:x+w], 0).astype(np.uint8), padding)
        names = [f"char_{i:02d}_binary.png", f"char_{i:02d}_gray_foreground.png"]
        for name, im in zip(names, [b,g]):
            if not cv2.imwrite(str(out/name), im):
                raise OSError("Could not save " + name)
            if not np.array_equal(cv2.imread(str(out/name),0), im):
                raise AssertionError("PNG round-trip failed.")
        _,st,ids = components(mask)
        rows.append(dict(index=i, reference_character=reference[i-1] if len(masks)==len(reference) else '',
                         x=x,y=y,width=w,height=h,area=int(mask.sum()),
                         connected_components=len(ids),
                         touches_roi_border=bool(x==0 or y==0 or x+w==binary.shape[1] or y+h==binary.shape[0]),
                         padding=padding,binary_path=f"{out_rel}/{names[0]}",
                         gray_foreground_path=f"{out_rel}/{names[1]}"))
    with (out/'index.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    label_image=np.zeros(binary.shape,np.uint8)
    for i,m in enumerate(masks,1): label_image[m]=i
    cv2.imwrite(str(out/'labels.png'),label_image)
    metadata=dict(coordinate_system='Task 3 ROI; x/y are 0-based; width/height extents are exclusive',
                  roi_origin_in_full_image=cfg["roi_origin"], roi_shape=list(binary.shape),
                  foreground=255,background=0,reading_order='left to right',
                  reference_string=reference,reference_use='manual check only, not a classifier prediction',
                  segmentation_parameters=dict(band_fraction=.05,centre_weight=.2,step_weight=.05),
                  limitations=['Width-guided assumption: roughly equal widths and at most two characters per component.',
                               ('Original Task 4 D4 component touches top/bottom; padding cannot recover clipped source pixels.'
                                if line == "HD44780A00" else
                                'The Task 7 dataset has no M or 2 class; only the 7 of this line can be classified correctly.'),
                               'No pixel-level ground-truth masks; counts and conservation do not establish segmentation accuracy.',
                               'Classifiers must validate input polarity, sizing and domain mismatch against their training data.'],
                  input_sha256={name:hashlib.sha256((root/'data/processed'/name).read_bytes()).hexdigest()
                                for name in cfg["inputs"]},
                  environment=dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__),
                  components=decisions,characters=rows)
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return rows

def make_figures(binary, masks, decisions, root=ROOT):
    import matplotlib.pyplot as plt
    fig_dir=root/'report_figs';fig_dir.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(fig_dir/name,dpi=180,bbox_inches='tight');plt.close(fig)
    outline=inner_outline(binary)
    fig,axes=plt.subplots(2,1,figsize=(14,5))
    for ax,im,title in zip(axes,[binary,outline],['Task 4 input: 7 components','Task 5: inner outline, including hole boundaries']):
        ax.imshow(im,cmap='gray',vmin=0,vmax=1);ax.set_title(title);ax.axis('off')
    save(fig,'T5_01_character_outlines.png')
    contours,hierarchy=cv2.findContours(binary.astype(np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    vis=np.zeros((*binary.shape,3),np.uint8)
    outer=inner=0
    for k,c in enumerate(contours):
        is_outer=hierarchy[0,k,3]<0
        outer+=int(is_outer);inner+=int(not is_outer)
        cv2.drawContours(vis,[c],-1,(0,210,255) if is_outer else (255,150,0),1)
    fig,ax=plt.subplots(figsize=(14,3));ax.imshow(vis);ax.axis('off')
    ax.set_title(f'Task 5 contour hierarchy: {outer} external contours (cyan), {inner} hole contours (orange)')
    save(fig,'T5_02_contour_hierarchy.png')
    merged=[d for d in decisions if d['seam'] is not None]
    fig,axes=plt.subplots(2,len(merged),figsize=(12,7),squeeze=False)
    for col,d in enumerate(merged):
        x,y,w,h=d['bbox'];local=binary[y:y+h,x:x+w]
        path=np.asarray(d['seam'])-x
        axes[0,col].imshow(local,cmap='gray');axes[0,col].plot(path-.5,np.arange(h),color='red',lw=1)
        axes[0,col].set_title(f'Pair at ROI x={x}; seam near midpoint');axes[0,col].axis('off')
        projection=local.sum(0)
        axes[1,col].plot(projection);axes[1,col].axvline(w/2,color='gray',ls='--',label='midpoint')
        axes[1,col].axvspan(w/2-round(w*.05),w/2+round(w*.05),alpha=.2,label='seam band')
        axes[1,col].set_xlabel('Local column');axes[1,col].set_ylabel('Foreground count');axes[1,col].legend()
    save(fig,'T6_01_pair_splitting.png')
    colour=np.zeros((*binary.shape,3)); cmap=plt.get_cmap('tab10')
    fig,ax=plt.subplots(figsize=(14,3))
    for i,m in enumerate(masks): colour[m]=cmap(i)[:3]
    ax.imshow(colour)
    for i,m in enumerate(masks,1):
        yy,xx=np.nonzero(m);ax.text(xx.mean(),-7,str(i),ha='center',fontsize=11)
    ax.set_ylim(binary.shape[0],-15);ax.axis('off');ax.set_title('Task 6: ordered segment IDs (reference checked separately)')
    save(fig,'T6_02_labelled_characters.png')
    fig,axes=plt.subplots(2,5,figsize=(12,6))
    for i,(ax,m) in enumerate(zip(axes.flat,masks),1):
        yy,xx=np.nonzero(m);crop=m[yy.min():yy.max()+1,xx.min():xx.max()+1]
        ax.imshow(np.pad(crop,8),cmap='gray',vmin=0,vmax=1)
        ax.set_title(f'{i:02d}: reference {REFERENCE[i-1]}');ax.axis('off')
    save(fig,'T6_03_character_gallery.png')
    # Quantify seam sensitivity and baseline contacts; visual review remains essential.
    sensitivity=[]
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,d in zip(axes,merged):
        x,y,w,h=d['bbox'];local=binary[y:y+h,x:x+w]
        ax.imshow(local,cmap='gray')
        for frac in [.03,.05,.08]:
            s=find_seam(local,frac,.2)
            ax.plot(s-.5,np.arange(h),label=f'band {frac:.0%}')
            sensitivity.append(dict(component_x=x,band_fraction=frac,
                seam_min=int(s.min()+x),seam_max=int(s.max()+x),
                seam_horizontal_contacts=seam_contacts(binary,d,s+x),
                midpoint_horizontal_contacts=seam_contacts(binary,d,np.full(h,x+w//2))))
        ax.set_title(f'Pair at x={x}');ax.axis('off');ax.legend(loc='lower left',fontsize=8)
    save(fig,'T6_04_seam_sensitivity.png')
    out=root/'data/processed/task6'
    with (out/'sensitivity.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(sensitivity[0]));writer.writeheader();writer.writerows(sensitivity)
    cv2.imwrite(str(root/'data/processed/T5_outline.png'),outline.astype(np.uint8)*255)
    return dict(external_contours=outer,hole_contours=inner),sensitivity

def make_figures_7m2(binary, masks, decisions, root=ROOT):
    """One compact figure for the 7M2 line: binary, outline, seam and labelled crops."""
    import matplotlib.pyplot as plt
    fig_dir=root/'report_figs';fig_dir.mkdir(exist_ok=True)
    outline=inner_outline(binary)
    contours,hierarchy=cv2.findContours(binary.astype(np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    outer=int(sum(hierarchy[0,k,3]<0 for k in range(len(contours))));inner=len(contours)-outer
    reference=LINES['7M2']['reference']
    fig=plt.figure(figsize=(12,2.6))
    grid=fig.add_gridspec(1,3+len(masks),width_ratios=[2.2,2.2,1.6]+[0.8]*len(masks))
    ax=fig.add_subplot(grid[0]);ax.imshow(binary,cmap='gray');ax.set_title('Task 4: binary');ax.axis('off')
    ax=fig.add_subplot(grid[1]);ax.imshow(outline,cmap='gray')
    ax.set_title(f'Task 5: outline ({outer} external, {inner} hole)');ax.axis('off')
    merged=[d for d in decisions if d['seam'] is not None]
    ax=fig.add_subplot(grid[2])
    if merged:
        d=merged[0];x,y,w,h=d['bbox'];ax.imshow(binary[y:y+h,x:x+w],cmap='gray')
        ax.plot(np.asarray(d['seam'])-x-.5,np.arange(h),color='red',lw=1);ax.set_title('Task 6: seam')
    ax.axis('off')
    for i,m in enumerate(masks):
        yy,xx=np.nonzero(m);crop=m[yy.min():yy.max()+1,xx.min():xx.max()+1]
        ax=fig.add_subplot(grid[3+i]);ax.imshow(np.pad(crop,8),cmap='gray',vmin=0,vmax=1)
        ax.set_title(f'{i+1:02d}: {reference[i] if len(masks)==len(reference) else "?"}');ax.axis('off')
    fig.tight_layout();fig.savefig(fig_dir/'T6_05_7M2_segmentation.png',dpi=180,bbox_inches='tight');plt.close(fig)
    return dict(external_contours=outer,hole_contours=inner),[]

def run(root=ROOT, line="HD44780A00"):
    binary,gray=load_inputs(root,line)
    masks,decisions,width=segment(binary)
    rows=export_characters(binary,gray,masks,decisions,root,line=line)
    if line=="HD44780A00":
        contours,sensitivity=make_figures(binary,masks,decisions,root)
    else:
        contours,sensitivity=make_figures_7m2(binary,masks,decisions,root)
    summary=dict(input_components=len(decisions),estimated_single_width=width,
                 output_segments=len(masks),foreground_pixels=int(binary.sum()),
                 foreground_conserved=True,all_segments_single_component=all(r['connected_components']==1 for r in rows),
                 border_touching_ids=[r['index'] for r in rows if r['touches_roi_border']],
                 contour_counts=contours)
    (root/LINES[line]['out']/'validation.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary,rows,sensitivity

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--line',choices=list(LINES),default='HD44780A00',
                        help='text line to segment (default: HD44780A00, the Tasks 3-6 line)')
    args=parser.parse_args()
    summary,rows,_=run(args.root,args.line)
    print(json.dumps(summary,indent=2))
    print(f"Exports: {LINES[args.line]['out']}/index.csv and char_XX_*.png")
