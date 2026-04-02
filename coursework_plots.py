"""
coursework_plots.py
Interactive Plotly plotting functions

All functions accept numpy/Python data and return a plotly.graph_objects.Figure.
Pass save_path='figs/foo.pdf' to save (requires kaleido); falls back to .html.
"""

from __future__ import annotations
import math
import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Colour palette (matches the original matplotlib palette) ──────────────────
_BLUE   = '#2ca02c'
_ORANGE = '#e377c2'
_GREEN  = '#2ca02c'
_RED    = '#d62728'
_PURPLE = '#9467bd'
_GOLD   = '#ffd700'
_TEAL   = 'steelblue'

# ── Save helper ───────────────────────────────────────────────────────────────

def _save(fig: go.Figure, path: str | None) -> None:
    if path is None:
        return
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.pdf', '.png', '.svg', '.webp'):
        try:
            fig.write_image(path)
            print(f'Saved {path}')
        except Exception as e:
            html = os.path.splitext(path)[0] + '.html'
            fig.write_html(html, include_plotlyjs='cdn')
            print(f'kaleido unavailable ({e}) — saved {html}')
    else:
        fig.write_html(path, include_plotlyjs='cdn')
        print(f'Saved {path}')


# ─────────────────────────────────────────────────────────────────────────────
# 1. EDA
# ─────────────────────────────────────────────────────────────────────────────

def plot_eda(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, X_test: np.ndarray,
    save_path: str | None = None
) -> go.Figure:
    """Two-panel EDA: training data (coloured by class) + val/test data."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=['Training data (800 examples)',
                                        'Validation & Test data'])

    for cls, col, name in ((0, _BLUE, 'Class 0'), (1, _ORANGE, 'Class 1')):
        m = y_train == cls
        fig.add_trace(go.Scatter(
            x=X_train[m, 0], y=X_train[m, 1], mode='markers',
            marker=dict(color=col, size=4, opacity=0.6),
            name=name, legendgroup=name
        ), row=1, col=1)

    for xs, col, name in ((X_val, _GREEN, 'Val (200)'), (X_test, _RED, 'Test (200)')):
        fig.add_trace(go.Scatter(
            x=xs[:, 0], y=xs[:, 1], mode='markers',
            marker=dict(color=col, size=5, opacity=0.7),
            name=name
        ), row=1, col=2)

    fig.update_xaxes(title_text='x₁', scaleanchor='y', scaleratio=1)
    fig.update_yaxes(title_text='x₂')
    fig.update_layout(title='Two-Moons Dataset EDA', height=450,
                      legend=dict(groupclick='toggleitem'))
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. Figure 1c — Invertibility & Log-det check
# ─────────────────────────────────────────────────────────────────────────────

def plot_fig1c(
    orig_np: np.ndarray, recon_np: np.ndarray, max_abs_error: float,
    analytic_logdet: float, numerical_logdet: float, logdet_abs_error: float,
    save_path: str | None = None
) -> go.Figure:
    """Invertibility scatter (y=x diagonal) + log-det bar comparison."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=[
                            f'Invertibility Check — max abs error = {max_abs_error:.2e}',
                            f'Log-Det Check (ε=1e-4) — abs error = {logdet_abs_error:.2e}'
                        ],
                        horizontal_spacing=0.30)
    lim = [float(orig_np.min()) - 0.1, float(orig_np.max()) + 0.1]

    for dim, col, label in ((0, _BLUE, 'x₁'), (1, _ORANGE, 'x₂')):
        fig.add_trace(go.Scatter(
            x=orig_np[:, dim], y=recon_np[:, dim], mode='markers',
            marker=dict(color=col, size=3, opacity=0.5), name=label
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=lim, y=lim, mode='lines',
        line=dict(color='black', dash='dash', width=1.5),
        name='y = x (perfect)', showlegend=True
    ), row=1, col=1)
    fig.update_xaxes(title_text='Original x', range=lim, row=1, col=1)
    fig.update_yaxes(title_text='Reconstructed x̂', range=lim,
                     scaleanchor='x', scaleratio=1, row=1, col=1)

    fig.add_trace(go.Bar(
        x=['Analytic log|det J|', 'Numerical log|det J|'],
        y=[analytic_logdet, numerical_logdet],
        marker_color=[_BLUE, _ORANGE],
        marker_line_color='black', marker_line_width=0.8,
        text=[f'{analytic_logdet:.5f}', f'{numerical_logdet:.5f}'],
        textposition='outside', name='log|det|', showlegend=False
    ), row=1, col=2)
    fig.update_yaxes(title_text='log|det J|', row=1, col=2)

    fig.update_layout(title='Figure 1c', height=480, width=1000)
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. Figure 2a — Tiny-subset training curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_fig2a(
    tiny_losses: list[float],
    tinyset_final_nll: float, tiny_val_nll: float,
    model_n_layers: int, model_hidden: int, tiny_n_steps: int,
    save_path: str | None = None
) -> go.Figure:
    steps = np.arange(1, len(tiny_losses) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=steps, y=tiny_losses, mode='lines',
        line=dict(color=_BLUE, width=1), opacity=0.8, name='Train NLL'
    ))
    fig.add_hline(y=tinyset_final_nll, line=dict(color=_RED, dash='dash', width=2),
                  annotation_text=f'Final train = {tinyset_final_nll:.4f}',
                  annotation_position='right')
    fig.add_hline(y=tiny_val_nll, line=dict(color=_ORANGE, dash='dot', width=2),
                  annotation_text=f'Val = {tiny_val_nll:.4f}  (gap = {tiny_val_nll-tinyset_final_nll:.4f})',
                  annotation_position='right')
    fig.update_layout(
        title=f'Figure 2a: Tiny-subset training (K={model_n_layers}, H={model_hidden}, {tiny_n_steps} steps)',
        xaxis_title='Training step', yaxis_title='NLL',
        height=420, legend=dict(x=0.7, y=0.9),
        margin=dict(r=160)
    )
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Hyperparameter selection — heatmap + lines
# ─────────────────────────────────────────────────────────────────────────────

def plot_hp_selection(
    hp_results: dict, K_SWEEP: list, H_SWEEP: list,
    best_K: int, best_H: int, hp_steps: int,
    save_path: str | None = None
) -> go.Figure:
    grid = np.array([[hp_results[(K, H)] for H in H_SWEEP] for K in K_SWEEP])

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=['Val NLL heatmap (K × H)',
                                        'Val NLL vs K (by hidden width H)'])

    # Left: heatmap
    text_vals = [[f'{grid[i, j]:.3f}' for j in range(len(H_SWEEP))]
                 for i in range(len(K_SWEEP))]
    fig.add_trace(go.Heatmap(
        z=grid, x=[f'H={h}' for h in H_SWEEP], y=[f'K={k}' for k in K_SWEEP],
        colorscale='RdYlGn', reversescale=True,
        text=text_vals, texttemplate='%{text}', textfont_size=11,
        colorbar=dict(title='Val NLL', x=0.45)
    ), row=1, col=1)

    # Right: lines
    palette = [_RED, _BLUE, _GREEN, _PURPLE, _ORANGE]
    for H, col in zip(H_SWEEP, palette):
        vals = [hp_results[(K, H)] for K in K_SWEEP]
        fig.add_trace(go.Scatter(
            x=K_SWEEP, y=vals, mode='lines+markers',
            line=dict(color=col, width=2), marker=dict(size=7),
            name=f'H={H}'
        ), row=1, col=2)

    fig.add_shape(type='line', x0=best_K, x1=best_K, y0=0, y1=1,
                  xref='x2', yref='y2 domain',
                  line=dict(color=_GOLD, dash='dash', width=2))
    fig.add_annotation(x=best_K, y=1, xref='x2', yref='y2 domain',
                       text=f'K={best_K}', showarrow=False,
                       yanchor='bottom', font=dict(color=_GOLD))
    fig.update_xaxes(title_text='Coupling layers K', tickvals=K_SWEEP, row=1, col=2)
    fig.update_yaxes(title_text='Validation NLL', row=1, col=2)

    fig.update_layout(
        title=f'Hyperparameter selection — {hp_steps}-step runs, val NLL criterion<br>'
              f'Selected: K={best_K}, H={best_H}  (val NLL={hp_results[(best_K,best_H)]:.4f})',
        height=460
    )
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5. Figure 2c — Full training curves + samples
# ─────────────────────────────────────────────────────────────────────────────

def plot_fig2c(
    full_losses: list[float], full_val_losses: list[float],
    final_train_nll: float, final_val_nll: float, final_test_nll: float,
    X_train_np: np.ndarray, full_samples_np: np.ndarray,
    full_n_steps: int, save_path: str | None = None
) -> go.Figure:
    steps = np.arange(1, len(full_losses) + 1)
    w = max(1, full_n_steps // 50)

    def smooth(a):
        return np.convolve(a, np.ones(w) / w, mode='valid')

    s_tr  = smooth(np.array(full_losses))
    s_val = smooth(np.array(full_val_losses))

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=['Raw loss curves', f'Smoothed (MA-{w})', 'Generated vs data']
    )

    # Panel 1: raw
    fig.add_trace(go.Scatter(x=steps, y=full_losses, mode='lines',
                             line=dict(color=_BLUE, width=0.8), opacity=0.6,
                             name='Train NLL', legendgroup='train'), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=full_val_losses, mode='lines',
                             line=dict(color=_ORANGE, width=0.8), opacity=0.6,
                             name='Val NLL', legendgroup='val'), row=1, col=1)

    # Panel 2: smoothed
    s_steps = steps[:len(s_tr)]
    fig.add_trace(go.Scatter(x=s_steps, y=s_tr, mode='lines',
                             line=dict(color=_BLUE, width=2),
                             name=f'Train (MA-{w})', legendgroup='train',
                             showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=s_steps, y=s_val, mode='lines',
                             line=dict(color=_ORANGE, width=2),
                             name=f'Val (MA-{w})', legendgroup='val',
                             showlegend=False), row=1, col=2)
    fig.add_hline(y=final_train_nll, line=dict(color=_BLUE, dash='dash', width=1),
                  annotation_text=f'train={final_train_nll:.3f}', row=1, col=2)
    fig.add_hline(y=final_val_nll,   line=dict(color=_ORANGE, dash='dash', width=1),
                  annotation_text=f'val={final_val_nll:.3f}', row=1, col=2)

    # Panel 3: samples
    fig.add_trace(go.Scatter(
        x=X_train_np[:, 0], y=X_train_np[:, 1], mode='markers',
        marker=dict(color=_BLUE, size=3, opacity=0.4), name='Train data'
    ), row=1, col=3)
    fig.add_trace(go.Scatter(
        x=full_samples_np[:, 0], y=full_samples_np[:, 1], mode='markers',
        marker=dict(color=_ORANGE, size=3, opacity=0.4), name='Generated'
    ), row=1, col=3)
    fig.update_xaxes(scaleanchor='y3', scaleratio=1, row=1, col=3)

    fig.update_xaxes(title_text='Step', row=1, col=1)
    fig.update_xaxes(title_text='Step', row=1, col=2)
    fig.update_xaxes(title_text='x₁', row=1, col=3)
    fig.update_yaxes(title_text='NLL', row=1, col=1)
    fig.update_yaxes(title_text='NLL', row=1, col=2)
    fig.update_yaxes(title_text='x₂', row=1, col=3)

    fig.update_layout(
        title=f'Figure 2c: Full Training ({full_n_steps} steps) — '
              f'train={final_train_nll:.3f}  val={final_val_nll:.3f}  test={final_test_nll:.3f}',
        height=380, width=1200
    )
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6. Gradient norm dynamics
# ─────────────────────────────────────────────────────────────────────────────

def plot_grad_norms(
    grad_norms: np.ndarray, clip_thresh: float = 5.0,
    save_path: str | None = None
) -> go.Figure:
    gn = np.asarray(grad_norms)
    steps = np.arange(1, len(gn) + 1)
    w = max(1, len(gn) // 80)
    n_clipped = int((gn > clip_thresh).sum())
    gn_smooth = np.convolve(gn, np.ones(w) / w, mode='valid')

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=['Gradient norms over training',
                                        f'Grad norm distribution  (clipped: {n_clipped}/{len(gn)})'])

    # Left: over time
    fig.add_trace(go.Scatter(x=steps, y=gn, mode='lines',
                             line=dict(color=_BLUE, width=0.5), opacity=0.5,
                             name='Raw grad norm'), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=np.arange(w, len(gn) + 1), y=gn_smooth, mode='lines',
        line=dict(color=_ORANGE, width=2.5), name=f'MA-{w}'
    ), row=1, col=1)
    fig.add_hline(y=clip_thresh, line=dict(color=_RED, dash='dash', width=2),
                  annotation_text=f'Clip = {clip_thresh}', row=1, col=1)
    fig.update_xaxes(title_text='Step', row=1, col=1)
    fig.update_yaxes(title_text='Pre-clip grad norm', row=1, col=1)

    # Right: histogram
    bins = np.linspace(0, max(gn.max() * 1.05, clip_thresh * 1.1), 55)
    fig.add_trace(go.Histogram(
        x=gn, xbins=dict(start=bins[0], end=bins[-1], size=bins[1]-bins[0]),
        marker_color=_BLUE, opacity=0.75, name=f'All steps ({len(gn)})'
    ), row=1, col=2)
    fig.add_trace(go.Histogram(
        x=gn[gn > clip_thresh],
        xbins=dict(start=bins[0], end=bins[-1], size=bins[1]-bins[0]),
        marker_color=_RED, opacity=0.75, name=f'Clipped ({n_clipped})'
    ), row=1, col=2)
    fig.add_vline(x=clip_thresh, line=dict(color=_RED, dash='dash', width=2), row=1, col=2)
    fig.update_xaxes(title_text='Pre-clip grad norm', row=1, col=2)
    fig.update_yaxes(title_text='Count', row=1, col=2)
    fig.update_layout(barmode='overlay')

    fig.update_layout(
        title=f'Gradient Norm Dynamics — Median={np.median(gn):.2f}  '
              f'Mean={gn.mean():.2f}  Max={gn.max():.2f}  '
              f'Clipped={n_clipped/len(gn)*100:.1f}%',
        height=380, width=1100
    )
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 8. Flow as density transformer (Fig 16.1 / 16.4 analogue)
# ─────────────────────────────────────────────────────────────────────────────

def plot_flow_transformer_16_1(
    z_np: np.ndarray, x_mdl: np.ndarray, X_train_np: np.ndarray,
    K: int, save_path: str | None = None
) -> go.Figure:
    """3-panel: base density | marginal z1→x1 | model density."""
    col_z1 = z_np[:, 0]
    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=[
                            'Base density p_z ~ N(0,I)',
                            f'Forward mapping z₁→x₁ (K={K} layers)',
                            'Model density p_x (two-moons)'
                        ],
                        horizontal_spacing=0.12)

    # Panel 1: base scatter
    fig.add_trace(go.Scatter(
        x=z_np[:, 0], y=z_np[:, 1], mode='markers',
        marker=dict(color=col_z1, colorscale='RdBu', size=3, opacity=0.4,
                    showscale=False),
        name='Base samples'
    ), row=1, col=1)
    # Gaussian contours (manual)
    gx = np.linspace(-3.5, 3.5, 60)
    G1, G2 = np.meshgrid(gx, gx)
    Gz = np.exp(-0.5 * (G1**2 + G2**2)) / (2 * math.pi)
    fig.add_trace(go.Contour(
        x=gx, y=gx, z=Gz, colorscale='Blues',
        showscale=False, ncontours=4, contours_coloring='lines',
        line_width=1.5, name='N(0,I)'
    ), row=1, col=1)
    fig.update_xaxes(title_text='z₁', range=[-3.5, 3.5],
                     scaleanchor='y', scaleratio=1, row=1, col=1)
    fig.update_yaxes(title_text='z₂', range=[-3.5, 3.5], row=1, col=1)

    # Panel 2: marginal z1 → x1
    fig.add_trace(go.Scatter(
        x=z_np[:, 0], y=x_mdl[:, 0], mode='markers',
        marker=dict(color=col_z1, colorscale='RdBu', size=3, opacity=0.3,
                    showscale=False),
        name='z₁ → x₁'
    ), row=1, col=2)
    fig.update_xaxes(title_text='z₁ (base)', row=1, col=2)
    fig.update_yaxes(title_text='x₁ (model)', row=1, col=2)

    # Panel 3: model density
    fig.add_trace(go.Scatter(
        x=x_mdl[:, 0], y=x_mdl[:, 1], mode='markers',
        marker=dict(color=col_z1, colorscale='RdBu', size=3, opacity=0.4,
                    showscale=True, colorbar=dict(title='z₁', x=1.02)),
        name='Flow samples'
    ), row=1, col=3)
    fig.add_trace(go.Scatter(
        x=X_train_np[:, 0], y=X_train_np[:, 1], mode='markers',
        marker=dict(color='black', size=4, opacity=0.25),
        name='Train data'
    ), row=1, col=3)
    fig.update_xaxes(title_text='x₁', range=[-2.5, 2.5], row=1, col=3)
    fig.update_yaxes(title_text='x₂', range=[-1.5, 1.5], row=1, col=3)

    fig.update_layout(
        title='Normalising Flow — Transforming Probability Distributions',
        height=480, width=1100
    )
    _save(fig, save_path)
    return fig


def plot_flow_transformer_16_4(
    stages: list[np.ndarray], K: int,
    save_path: str | None = None
) -> go.Figure:
    """K+1 panels: layer-by-layer forward transformation (base → data)."""
    n = len(stages)
    ncols = 5
    nrows = math.ceil(n / ncols)
    titles = []
    for i in range(n):
        if i == 0:   titles.append('z ~ N(0,I)  [Base]')
        elif i == K: titles.append(f'x = f[z]  [Model]')
        else:         titles.append(f'After f_{i-1}  (mask={(i-1)%2})')

    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles,
                        horizontal_spacing=0.10, vertical_spacing=0.18)

    colors = [f'hsl({int(220 + 140*i/(K))},70%,50%)' for i in range(n)]
    for i, (stage, col) in enumerate(zip(stages, colors)):
        r, c = divmod(i, ncols)
        fig.add_trace(go.Scatter(
            x=stage[:, 0], y=stage[:, 1], mode='markers',
            marker=dict(color=col, size=3, opacity=0.4),
            showlegend=False
        ), row=r + 1, col=c + 1)
        fig.update_xaxes(range=[-4, 4], row=r + 1, col=c + 1)
        fig.update_yaxes(range=[-3, 3], row=r + 1, col=c + 1)

    fig.update_layout(
        title=f'Flow: Layer-by-Layer Transformation (K={K} coupling layers)',
        height=320 * nrows + 80, width=320 * ncols
    )
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 10. Latent space visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_latent_space(
    Z_np: np.ndarray, y_all: np.ndarray,
    save_path: str | None = None
) -> go.Figure:
    colours = np.where(y_all == 0, _BLUE, _RED)
    theta = np.linspace(0, 2 * math.pi, 300)

    # Gaussian contour grid
    zg = np.linspace(-3.5, 3.5, 80)
    ZZa, ZZb = np.meshgrid(zg, zg)
    log_pz = -0.5 * (ZZa**2 + ZZb**2) - math.log(2 * math.pi)

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=[
                            'Latent z = f⁻¹(x)  (blue=moon 0, red=moon 1)',
                            'Latent points over N(0,I) contours'
                        ])

    for cls, col, name in ((0, _BLUE, 'Moon 0'), (1, _RED, 'Moon 1')):
        m = y_all == cls
        for c in (1, 2):
            fig.add_trace(go.Scatter(
                x=Z_np[m, 0], y=Z_np[m, 1], mode='markers',
                marker=dict(color=col, size=4, opacity=0.5),
                name=name, legendgroup=name, showlegend=(c == 1)
            ), row=1, col=c)

    # σ-circles
    for r, lbl, dash in ((1, '1σ', 'dash'), (2, '2σ', 'dot')):
        for c in (1, 2):
            fig.add_trace(go.Scatter(
                x=r * np.cos(theta), y=r * np.sin(theta), mode='lines',
                line=dict(color='black', dash=dash, width=1.5),
                name=f'r={r} ({lbl})', legendgroup=f'r{r}', showlegend=(c == 1)
            ), row=1, col=c)

    # Contour on right panel
    fig.add_trace(go.Contour(
        x=zg, y=zg, z=log_pz, colorscale='Blues',
        showscale=False, ncontours=15, contours_coloring='heatmap', opacity=0.6
    ), row=1, col=2)

    for c in (1, 2):
        fig.update_xaxes(title_text='z₁', scaleanchor=f'y{c}', scaleratio=1, row=1, col=c)
        fig.update_yaxes(title_text='z₂', row=1, col=c)

    fig.update_layout(title='Latent Space Visualisation', height=460)
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 11. Layer-by-layer flow trajectory (inverse direction: x → z)
# ─────────────────────────────────────────────────────────────────────────────

def plot_flow_trajectory(
    intermediates: list[np.ndarray], y_traj: np.ndarray,
    save_path: str | None = None
) -> go.Figure:
    K = len(intermediates)
    ncols = 5
    nrows = math.ceil(K / ncols)
    colours = np.where(y_traj == 0, _BLUE, _RED)
    titles = []
    for k in range(K):
        if k == 0:       titles.append('k=0 (data x)')
        elif k == K - 1: titles.append(f'k={k} (latent z)')
        else:             titles.append(f'k={k}')

    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles,
                        horizontal_spacing=0.10, vertical_spacing=0.18)

    for k, h in enumerate(intermediates):
        r, c = divmod(k, ncols)
        pts = np.asarray(h)
        fig.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1], mode='markers',
            marker=dict(color=colours, size=5, opacity=0.7),
            showlegend=False
        ), row=r + 1, col=c + 1)
        fig.update_xaxes(
            scaleanchor=f'y{k+1}' if k > 0 else 'y',
            scaleratio=1, row=r + 1, col=c + 1
        )

    fig.update_layout(
        title='Layer-by-Layer Inverse Flow Trajectory (blue=moon 0, red=moon 1)',
        height=340 * nrows + 80, width=340 * ncols
    )
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 12. 2D histogram comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_histogram_comparison(
    X_real: np.ndarray, X_gen: np.ndarray,
    bins: int = 40, save_path: str | None = None
) -> go.Figure:
    rng = [[-3.0, 3.0], [-1.5, 2.5]]
    H_real, xe, ye = np.histogram2d(X_real[:, 0], X_real[:, 1], bins=bins, range=rng)
    H_gen,  _,  _  = np.histogram2d(X_gen[:, 0],  X_gen[:, 1],  bins=bins, range=rng)
    H_real /= H_real.sum();  H_gen /= H_gen.sum()
    vmax = max(H_real.max(), H_gen.max())
    xc = 0.5 * (xe[:-1] + xe[1:]);  yc = 0.5 * (ye[:-1] + ye[1:])

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=['Real data', 'Generated (5 000 samples)',
                                        'Difference (real − gen)'],
                        horizontal_spacing=0.12)

    for col, Z, cscale, rev, zmm in [
        (1, H_real.T, 'Hot', True,  (0, vmax)),
        (2, H_gen.T,  'Hot', True,  (0, vmax)),
        (3, (H_real - H_gen).T, 'RdBu', False, None),
    ]:
        kw = dict(zmin=zmm[0], zmax=zmm[1]) if zmm else {}
        fig.add_trace(go.Heatmap(
            x=xc, y=yc, z=Z, colorscale=cscale, reversescale=rev,
            **kw
        ), row=1, col=col)
        fig.update_xaxes(title_text='x₁', row=1, col=col)
        fig.update_yaxes(title_text='x₂', row=1, col=col)

    fig.update_layout(title='Generated vs Real Data — 2D Histogram Comparison',
                      height=380, width=850)
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 13. Flow surgery — scatter samples
# ─────────────────────────────────────────────────────────────────────────────

def plot_surgery_samples(
    surgery_samples: dict, alphas: list,
    n_surgery: int, save_path: str | None = None
) -> go.Figure:
    all_pts = np.vstack(list(surgery_samples.values()))
    pad = 0.5
    x1r = [all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad]
    x2r = [all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad]

    ncols = len(alphas)
    fig = make_subplots(rows=1, cols=ncols,
                        subplot_titles=[f'α = {a}' for a in alphas],
                        horizontal_spacing=0.10)

    for i, alpha in enumerate(alphas, 1):
        pts = surgery_samples[alpha]
        fig.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1], mode='markers',
            marker=dict(color='steelblue', size=4, opacity=0.5),
            showlegend=False
        ), row=1, col=i)
        fig.update_xaxes(title_text='x₁', range=x1r,
                         scaleanchor=f'y{i}' if i > 1 else 'y',
                         scaleratio=1, row=1, col=i)
        fig.update_yaxes(title_text='x₂', range=x2r, row=1, col=i)

    fig.update_layout(
        title=f'Figure 3b: Flow Surgery ({n_surgery} samples per panel)',
        height=460, width=max(360 * ncols, 900)
    )
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 16. Depth ablation
# ─────────────────────────────────────────────────────────────────────────────

def plot_depth_ablation(
    depth_results: dict,
    samples_k_min: tuple[int, np.ndarray],
    samples_k_max: tuple[int, np.ndarray],
    save_path: str | None = None
) -> go.Figure:
    Ks = sorted(depth_results.keys())
    tr = [depth_results[k]['train_nll'] for k in Ks]
    vl = [depth_results[k]['val_nll']   for k in Ks]
    ts = [depth_results[k]['test_nll']  for k in Ks]
    k_min, s_min = samples_k_min
    k_max, s_max = samples_k_max

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=[
                            'NLL vs Depth',
                            f'K={k_min} samples  (test={depth_results[k_min]["test_nll"]:.3f})',
                            f'K={k_max} samples  (test={depth_results[k_max]["test_nll"]:.3f})'
                        ],
                        horizontal_spacing=0.12)

    for nll_vals, col, name, sym in [
        (tr, _BLUE,   'Train NLL', 'circle'),
        (vl, _GREEN,  'Val NLL',   'square'),
        (ts, _RED,    'Test NLL',  'triangle-up')
    ]:
        fig.add_trace(go.Scatter(
            x=Ks, y=nll_vals, mode='lines+markers',
            line=dict(color=col, width=2),
            marker=dict(color=col, size=8, symbol=sym), name=name
        ), row=1, col=1)

    fig.update_xaxes(title_text='Coupling layers K', tickvals=Ks, row=1, col=1)
    fig.update_yaxes(title_text='NLL (nats)', row=1, col=1)

    for col_i, pts in ((2, s_min), (3, s_max)):
        col = _BLUE if col_i == 2 else _RED
        fig.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1], mode='markers',
            marker=dict(color=col, size=4, opacity=0.5), showlegend=False
        ), row=1, col=col_i)
        fig.update_xaxes(range=[-3, 4], row=1, col=col_i)
        fig.update_yaxes(range=[-2, 3], row=1, col=col_i)

    fig.update_layout(title='Depth Ablation — NLL vs K and sample quality',
                      height=480, width=1100)
    _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 18. Batch size ablation
# ─────────────────────────────────────────────────────────────────────────────

def plot_batch_ablation(
    batch_results: dict, save_path: str | None = None
) -> go.Figure:
    Bs = sorted(batch_results.keys())
    vl  = [batch_results[b]['val_nll']  for b in Bs]
    ts  = [batch_results[b]['test_nll'] for b in Bs]
    stp = [batch_results[b]['steps']    for b in Bs]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=Bs, y=vl, mode='lines+markers+text',
                             line=dict(color=_GREEN, width=2),
                             marker=dict(symbol='square', size=8),
                             text=[f'{s} steps' for s in stp],
                             textposition='top center',
                             name='Val NLL'))
    fig.add_trace(go.Scatter(x=Bs, y=ts, mode='lines+markers',
                             line=dict(color=_RED, width=2),
                             marker=dict(symbol='triangle-up', size=8),
                             name='Test NLL'))

    fig.update_layout(
        title='Batch Size Ablation (equal FLOP budget = 256 000 example-passes)',
        xaxis=dict(title='Batch size B', type='log', tickvals=Bs, ticktext=[str(b) for b in Bs]),
        yaxis_title='NLL (nats)', height=420, legend=dict(x=0.7, y=0.9)
    )
    _save(fig, save_path)
    return fig


