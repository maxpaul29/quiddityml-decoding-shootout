"""Data loaders and plot helpers for this project (from QuiddityML)."""
import math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import json as _json
import math as _math

def plot_bars(categories, series, title='', ylabel='', log=False):
    """Draw grouped bars: one group per category, one bar per (label, values) series."""
    out = [{'label': label, 'values': [float('%.4g' % float(v)) for v in values]} for label, values in series]
    print('@@PLOT@@' + _json.dumps({'kind': 'bars', 'title': title, 'ylabel': ylabel, 'log': log, 'categories': [str(c) for c in categories], 'series': out}))

def _clean_big(values):
    """Plain floats up to the first one that is not finite (huge values are kept: a plot of an explosion should show it)."""
    out = []
    for v in values:
        v = float(v)
        if not _math.isfinite(v):
            break
        out.append(float('%.6g' % v))
    return out

def plot_lines(series, title='', xlabel='step', ylabel='', log=False, logx=False):
    """Draw one line per (label, xs, ys) triple, or (label, ys) against the step number."""
    out = []
    for item in series:
        label, xs, ys = (item[0], None, item[1]) if len(item) == 2 else item
        ys = _clean_big(ys)
        entry = {'label': label, 'ys': ys}
        if xs is not None:
            entry['xs'] = [float('%.6g' % float(v)) for v in list(xs)[:len(ys)]]
        out.append(entry)
    print('@@PLOT@@' + _json.dumps({'kind': 'curves', 'title': title, 'xlabel': xlabel, 'ylabel': ylabel, 'log': log, 'logx': logx, 'nocap': True, 'series': out}))

def running_mean(values, k=20):
    """Each value replaced by the mean of the last k values up to it, so a noisy loss curve shows its trend."""
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += float(v)
        if i >= k:
            total -= float(values[i - k])
        out.append(total / min(i + 1, k))
    return out

_STORY = """The lighthouse stood at the end of a long stone path, and the keeper walked that path every evening before the sun went down. His name was Tomas, and he had kept the light for eleven years. He liked the walking more than the climbing. The stairs inside the tower turned and turned, one hundred and twelve of them, and by the top his knees always reminded him how old he was getting.

On the first evening of autumn the wind came early. It pushed against the door as he opened it and filled the tower with the smell of salt and rain. Tomas lit the small lamp by the stairs, counted the steps out loud as he always did, and reached the lamp room as the first heavy drops started to fall. He cleaned the glass, checked the oil, turned the great lens slowly by hand, and watched the beam sweep across the water.

Far out, a fishing boat was coming home. He could see its lights rising and falling with the waves. The boat was late, later than the others, and he knew whose boat it was. It belonged to Marta, who lived in the yellow house below the hill and who brought him bread on Sundays. She was the best sailor in the village and the most stubborn. She would never turn back while there were still fish to catch.

The rain grew harder. The waves broke over the rocks below the tower and threw white water halfway up the walls. Tomas kept the light turning. Every few minutes he looked for the boat, and every few minutes he found it, a little closer, a little lower in the water than he liked. He thought about calling the harbor, but the harbor could do nothing he was not already doing. The light was the only help he could give now, so he stayed beside it and kept it bright.

Near midnight the boat reached the narrow passage between the rocks. This was the dangerous part. The passage was wide enough on a calm day and frightening on a night like this. Tomas watched the small lights slow down, turn, wait, and turn again. He held his breath. Then the boat slipped through, rolled once in the calmer water behind the rocks, and moved steadily toward the harbor.

In the morning the storm was gone. The sea was flat and grey, and the path was covered with seaweed and broken shells. Tomas walked down slowly, tired from the long night. At the bottom of the path he found a basket with a loaf of warm bread, a jar of honey and a short note. The note said only: Thank you for keeping the light on. He laughed, because keeping the light on was the whole of his job, and because nobody had ever thanked him for it before.

He carried the basket home, made coffee, and ate the bread at the window while the gulls argued over the shells on the beach. Later that day he wrote a reply and left it at the yellow house. It said: Thank you for coming home. Next Sunday, when Marta brought the bread, they sat on the bench outside the tower and talked about the storm, the fish, the boat and the long winter that was coming. Neither of them mentioned the notes, and both of them kept theirs."""

_WINTER = """Winter arrived with snow on the hill and ice on the stone path. Tomas walked more carefully now, holding the rope that the village had fixed along the rocks. Some evenings the fog was so thick that the beam vanished a few meters from the glass, and he sounded the horn instead, long and low, every thirty seconds until morning. Marta still brought bread on Sundays. She complained about the cold, the prices at the market and the gulls that stole her bait, and he listened, nodding, happier than he admitted."""


def _clean(t):
    return ''.join(c for c in ' '.join(t.split()).lower() if c.isalpha() or c in ' .,')

def _char_data():
    train, test = _clean(_STORY), _clean(_WINTER)
    chars = sorted(set(train) | set(test))
    return train, test, chars

import re

class CharRNN(nn.Module):
    """A character language model: embedding, one nn.RNN layer, and a linear head with one score per character."""
    def __init__(self, vocab_size, emb_dim, hidden_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.rnn = nn.RNN(emb_dim, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, h=None):
        out, h = self.rnn(self.emb(x), h)
        return self.head(out), h

def train_lm(model, ids, steps=100, seq_len=30, batch=32, lr=0.02):
    """Train on random windows of the text with next-character cross-entropy and Adam; return the losses."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        starts = torch.randint(0, len(ids) - seq_len - 1, (batch,))
        x = torch.stack([ids[s:s + seq_len + 1] for s in starts.tolist()])
        logits, _ = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def load_dataset(name):
    """'story': the training story and a held-out passage, lowercased to letters, spaces, periods and commas, and their 27 characters."""
    return {'story': _char_data}[name]()



# ---- Plotting outside QuiddityML: matplotlib versions of the plot helpers above ----
import matplotlib.pyplot as plt

_COLORS = ['#e8b44a', '#6ea8fe', '#ec7c6c', '#b49cff', '#ff8fc4', '#555555']
_LABEL_COLORS = ['#6ea8fe', '#e8b44a', '#ec7c6c', '#b49cff']
# Blue where a model says 0, amber where it says 1, as in the app.
from matplotlib.colors import LinearSegmentedColormap as _LSC
_BLUE_AMBER = _LSC.from_list('blue_amber', ['#6ea8fe', '#f4f1ea', '#e8b44a'])


def _np(t):
    """A tensor or list as a NumPy array."""
    if hasattr(t, 'detach'):
        t = t.detach()
    if hasattr(t, 'numpy'):
        return t.numpy()
    return np.asarray(t)


def _finish(ax, title):
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_points(X, y, title=''):
    X, y = _np(X), _np(y).reshape(-1)
    fig, ax = plt.subplots(figsize=(5, 4))
    for k in sorted(set(int(v) for v in y)):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=14, color=_LABEL_COLORS[k % 4], label=f'label {k}')
    ax.legend()
    _finish(ax, title)


def plot_boundary(model, X, y, title='', features=None, n=200):
    Xn, yn = _np(X), _np(y).reshape(-1)
    x0, x1 = Xn[:, 0].min() - 0.3, Xn[:, 0].max() + 0.3
    y0, y1 = Xn[:, 1].min() - 0.3, Xn[:, 1].max() + 0.3
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    G = torch.tensor(np.c_[gx.ravel(), gy.ravel()], dtype=torch.float32)
    if features is not None:
        G = features(G)
    with torch.no_grad():
        p = _np(model(G)).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.contourf(gx, gy, p, levels=20, cmap=_BLUE_AMBER, alpha=0.55)
    for k in sorted(set(int(v) for v in yn)):
        m = yn == k
        ax.scatter(Xn[m, 0], Xn[m, 1], s=14, color=_LABEL_COLORS[k % 4], edgecolor='k', linewidth=0.3, label=f'label {k}')
    ax.legend()
    _finish(ax, title)


def plot_surface(loss_at, x_range, y_range, paths=None, minimum=None, title=''):
    (a0, a1), (b0, b1) = x_range, y_range
    gx, gy = np.meshgrid(np.linspace(a0, a1, 120), np.linspace(b0, b1, 120))
    z = np.vectorize(lambda u, v: float(loss_at(u, v)))(gx, gy)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.contourf(gx, gy, np.log1p(z), levels=30, cmap='plasma')
    for k, (label, path) in enumerate(paths or []):
        P = _np(path)
        ax.plot(P[:, 0], P[:, 1], '.-', color=['white', '#7fb8ff', '#ff8fc4', '#c9b6ff'][k % 4], label=label)
    if minimum is not None:
        ax.plot([minimum[0]], [minimum[1]], '*', color='white', markersize=14)
    ax.set_xlim(a0, a1)
    ax.set_ylim(b0, b1)
    if paths:
        ax.legend()
    _finish(ax, title)


def plot_curves(curves, title='', ylabel='loss', log=True):
    fig, ax = plt.subplots(figsize=(5, 4))
    for k, (label, values) in enumerate(curves):
        ax.plot(_np(values), color=_COLORS[k % 6], label=label)
    if log:
        ax.set_yscale('log')
    ax.set_xlabel('step')
    ax.set_ylabel(ylabel)
    ax.legend()
    _finish(ax, title)


def plot_lines(series, title='', xlabel='step', ylabel='', log=False, logx=False):
    fig, ax = plt.subplots(figsize=(5, 4))
    for k, item in enumerate(series):
        if len(item) == 2:
            label, ys = item
            ax.plot(_np(ys), color=_COLORS[k % 6], label=label)
        else:
            label, xs, ys = item
            ys = _np(ys)
            ax.plot(_np(list(xs))[:len(ys)], ys, color=_COLORS[k % 6], label=label)
    if log:
        ax.set_yscale('log')
    if logx:
        ax.set_xscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    _finish(ax, title)


def plot_fit(X, y, models=None, title=''):
    Xn, yn = _np(X).reshape(-1), _np(y).reshape(-1)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(Xn, yn, s=12, color='#9a96b8')
    xs = np.linspace(Xn.min(), Xn.max(), 50)
    for k, (label, model) in enumerate(models or []):
        a, b = slope_and_intercept(model)
        ax.plot(xs, a * xs + b, color=_COLORS[k % 6], label=label)
    if models:
        ax.legend()
    _finish(ax, title)


def plot_bars(categories, series, title='', ylabel='', log=False):
    fig, ax = plt.subplots(figsize=(5, 4))
    n = max(1, len(series))
    width = 0.8 / n
    for k, (label, values) in enumerate(series):
        xs = np.arange(len(categories)) + (k - (n - 1) / 2) * width
        ax.bar(xs, [float(v) for v in values], width, color=_COLORS[k % 6], label=label)
    ax.set_xticks(np.arange(len(categories)))
    ax.set_xticklabels([str(c) for c in categories])
    if log:
        ax.set_yscale('log')
    ax.set_ylabel(ylabel)
    if n > 1:
        ax.legend()
    _finish(ax, title)


def plot_images(images, captions=None, title='', bad=None):
    imgs = _np(images)
    count = imgs.shape[0]
    side = int(round(imgs[0].size ** 0.5))
    cols = min(count, 8)
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(1.2 * cols, 1.4 * rows), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        ax.axis('off')
        if k < count:
            ax.imshow(imgs[k].reshape(side, side), cmap='magma')
            if captions:
                ax.set_title(str(captions[k]), fontsize=8, color='#d9534f' if bad and bad[k] else 'black')
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()
