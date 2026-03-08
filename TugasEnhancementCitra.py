import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

print("Pipeline Enhancement Citra untuk Optimalisasi Visual Citra Underexposed dan Overexposed")
print("Siti Nurhaliza 24343025")
print("="*80)

# Load 3 Citra

def load_image(path, size=(512, 512)):
    img = Image.open(path).convert('L')
    img = img.resize(size)
    return np.array(img)

underexposed = load_image('Minggu 4/underexposed meong.jpg')            
overexposed  = load_image('Minggu 4/overexposed iza.jpg')
uneven       = load_image('Minggu 4/uneven iza.jpg')

images = {
    'underexposed': underexposed,
    'overexposed':  overexposed,
    'uneven':       uneven,
}

print("=== Karakteristik 3 Citra ===")
for lbl, img in images.items():
    print(f"{lbl:15} | mean={img.mean():.1f} | std={img.std():.1f} | "
          f"gelap={(img<80).sum()/img.size*100:.1f}% | "
          f"terang={(img>180).sum()/img.size*100:.1f}%")

# Point Processing

def negative_transform(img):
    return 255 - img

def log_transform(img):
    c = 255 / np.log(1 + 255)
    result = c * np.log(1 + img.astype(float))
    return np.clip(result, 0, 255).astype(np.uint8)

def gamma_transform(img, gamma):
    result = 255 * (img.astype(float) / 255) ** gamma
    return np.clip(result, 0, 255).astype(np.uint8)

# Histogram-based Enhancement

def contrast_stretching_manual(img, r_min=None, r_max=None):
    if r_min is None:
        r_min = int(img.min())
    if r_max is None:
        r_max = int(img.max())
    if r_max == r_min:
        return img.copy()
    result = (img.astype(float) - r_min) / (r_max - r_min) * 255
    return np.clip(result, 0, 255).astype(np.uint8)

def contrast_stretching_auto(img):
    r_min = np.percentile(img, 2)
    r_max = np.percentile(img, 98)
    return contrast_stretching_manual(img, r_min, r_max)

def histogram_equalization(img):
    hist = np.zeros(256, dtype=int)
    for px in img.flatten():
        hist[int(px)] += 1

    cdf = np.zeros(256, dtype=int)
    cdf[0] = hist[0]
    for i in range(1, 256):
        cdf[i] = cdf[i-1] + hist[i]

    cdf_min = cdf[cdf > 0].min()
    denom = img.size - cdf_min
    tf = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        if denom == 0:
            tf[i] = 0
        else:
            val = round((cdf[i] - cdf_min) / denom * 255)
            tf[i] = int(np.clip(val, 0, 255))

    return tf[img]

def clahe(img, clip_limit=2.0, tile_size=64):
    h, w = img.shape
    result = img.copy().astype(np.uint8)

    for row in range(0, h, tile_size):
        for col in range(0, w, tile_size):
            tile = img[row:row+tile_size, col:col+tile_size]
            if tile.size == 0:
                continue

            hist = np.zeros(256, dtype=np.int64)
            for px in tile.flatten():
                hist[int(px)] += 1

            clip_val = max(1, int(clip_limit * tile.size / 256))
            excess = 0
            for i in range(256):
                if hist[i] > clip_val:
                    excess += hist[i] - clip_val
                    hist[i] = clip_val
            hist += excess // 256

            cdf = np.zeros(256, dtype=np.int64)
            cdf[0] = hist[0]
            for i in range(1, 256):
                cdf[i] = cdf[i-1] + hist[i]

            cdf_nz = cdf[cdf > 0]
            if len(cdf_nz) == 0:
                continue
            cdf_min = int(cdf_nz.min())
            denom = int(tile.size) - cdf_min
            if denom == 0:
                continue

            tf = np.zeros(256, dtype=np.uint8)
            for i in range(256):
                val = round((int(cdf[i]) - cdf_min) / denom * 255)
                tf[i] = int(np.clip(val, 0, 255))

            result[row:row+tile_size, col:col+tile_size] = tf[tile]

    return result

# Evaluasi Efektivitas

def entropy(img):
    hist = np.zeros(256)
    for px in img.flatten():
        hist[int(px)] += 1
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    return round(-np.sum(hist * np.log2(hist)), 4)

def snr(original, enhanced):
    signal = np.mean(enhanced.astype(float))
    noise  = np.std(enhanced.astype(float) - original.astype(float)) + 1e-8
    return round(signal / noise, 2)

def show_histogram(ax, img, color='steelblue'):
    hist = np.zeros(256)
    for px in img.flatten():
        hist[int(px)] += 1
    ax.bar(range(256), hist, color=color, alpha=0.7, width=1)
    ax.set_xlim([0, 255])
    ax.set_yticks([])

# Point Processing

gammas = [0.4, 1.0, 2.5]
fig1, axes = plt.subplots(3, 6, figsize=(20, 10))
fig1.suptitle('Point Processing', fontsize=14, fontweight='bold')

col_titles = ['Original', 'Negative', 'Log', f'Gamma={gammas[0]}',
              f'Gamma={gammas[1]}', f'Gamma={gammas[2]}']
for c, t in enumerate(col_titles):
    axes[0, c].set_title(t, fontsize=9, fontweight='bold')

for r, (lbl, img) in enumerate(images.items()):
    results = [
        img,
        negative_transform(img),
        log_transform(img),
        gamma_transform(img, gammas[0]),
        gamma_transform(img, gammas[1]),
        gamma_transform(img, gammas[2]),
    ]
    for c, res in enumerate(results):
        axes[r, c].imshow(res, cmap='gray', vmin=0, vmax=255)
        if c == 0:
            axes[r, c].set_ylabel(lbl, fontsize=8)
        axes[r, c].axis('off')

plt.tight_layout()
plt.savefig('plot1_point_processing.png', dpi=100, bbox_inches='tight')
print("Saved: plot1_point_processing.png")
plt.show()

# Histogram-based Enhancement

methods = [
    ('Original',  lambda img: img),
    ('CS Manual', contrast_stretching_manual),
    ('CS Auto',   contrast_stretching_auto),
    ('HE Global', histogram_equalization),
    ('CLAHE',     clahe),
]
colors = ['gray', 'steelblue', 'orange', 'green', 'purple']

fig2, axes = plt.subplots(3, 10, figsize=(26, 9))
fig2.suptitle('Histogram-based Enhancement', fontsize=14, fontweight='bold')

for c, (mlbl, _) in enumerate(methods):
    axes[0, c*2].set_title(mlbl, fontsize=8, fontweight='bold')
    axes[0, c*2+1].set_title('Hist', fontsize=8)

for r, (lbl, img) in enumerate(images.items()):
    for c, (mlbl, func) in enumerate(methods):
        enhanced = func(img)
        axes[r, c*2].imshow(enhanced, cmap='gray', vmin=0, vmax=255)
        if c == 0:
            axes[r, c*2].set_ylabel(lbl, fontsize=7)
        axes[r, c*2].axis('off')
        show_histogram(axes[r, c*2+1], enhanced, color=colors[c])

plt.tight_layout()
plt.savefig('plot2_histogram_enhancement.png', dpi=100, bbox_inches='tight')
print("Saved: plot2_histogram_enhancement.png")
plt.show()

# Evaluasi Metrik

method_names = [m[0] for m in methods]
method_funcs = [m[1] for m in methods]

fig3, axes = plt.subplots(1, 3, figsize=(18, 5))
fig3.suptitle('Evaluasi Efektivitas (Entropy, Std Contrast, SNR)', fontsize=13, fontweight='bold')

print("\n=== Evaluasi Metrik ===")
for ci, (lbl, img) in enumerate(images.items()):
    entropies, contrasts, snrs = [], [], []

    print(f"\nCitra: {lbl}")
    print(f"{'Metode':<15} {'Entropy':>9} {'Std':>9} {'SNR':>9}")
    print('-' * 45)

    for func, name in zip(method_funcs, method_names):
        enhanced = func(img)
        e = entropy(enhanced)
        c = float(np.std(enhanced))
        s = snr(img, enhanced)
        entropies.append(e)
        contrasts.append(c)
        snrs.append(s)
        print(f"{name:<15} {e:>9.4f} {c:>9.2f} {s:>9.2f}")

    x = np.arange(len(method_names))
    axes[ci].bar(x - 0.25, entropies,                    0.25, label='Entropy',      color='steelblue', alpha=0.85)
    axes[ci].bar(x,         [c/10 for c in contrasts],   0.25, label='Std/10',       color='orange',    alpha=0.85)
    axes[ci].bar(x + 0.25,  [min(s, 20) for s in snrs],  0.25, label='SNR (cap 20)', color='green',     alpha=0.85)
    axes[ci].set_xticks(x)
    axes[ci].set_xticklabels(method_names, rotation=20, fontsize=8)
    axes[ci].set_title(f'Metrik: {lbl}', fontsize=10)
    axes[ci].legend(fontsize=8)
    axes[ci].set_ylim(0, 12)

plt.tight_layout()
plt.savefig('plot3_evaluasi.png', dpi=100, bbox_inches='tight')
print("\nSaved: plot3_evaluasi.png")
plt.show()

print("\n=== Selesai! ===")