"""Interpretabilidad de la CNN 1D (saliencia y Grad-CAM) y su comparación con los tránsitos del BLS."""
import numpy as np
import torch
from astropy.timeseries import BoxLeastSquares

from src.features import CADENCE_MIN, DURATIONS, PERIODS, _time_axis


def _inputs(clf, X: np.ndarray):
    """Entradas de la red: (curva como tensor, features tabulares o None), igual que en CNNClassifier.predict_proba.

    En una CNN híbrida (clf.n_tab > 0) las últimas n_tab columnas de X son las features; los mapas se calculan solo
    sobre la curva y tienen su largo. Se usa la curva sin desplazar: con tta_shifts la predicción promedia varios
    desplazamientos, y los mapas muestran el de desplazamiento 0.
    """
    return clf._split(np.atleast_2d(X))


def saliency(clf, X: np.ndarray) -> np.ndarray:
    """Mapa de saliencia: |d logit / d entrada| para cada punto de cada curva.

    Indica qué puntos cambiarían más la predicción si se movieran un poco. Es ruidoso punto a punto,
    por eso conviene suavizarlo (ver smooth) antes de graficarlo.
    """
    net = clf.net_.eval()
    x, tab = _inputs(clf, X)
    x.requires_grad_(True)
    net(x, tab).sum().backward()                 # cada curva solo influye en su propio logit
    return x.grad.abs().squeeze(1).numpy()


def grad_cam(clf, X: np.ndarray, layer: int | None = None) -> np.ndarray:
    """Grad-CAM 1D sobre una capa de clf.net_.features (por defecto la ReLU del último bloque, antes del pooling).

    Pondera cada filtro de esa capa por el gradiente medio del logit respecto de su activación, suma los filtros
    y aplica ReLU: quedan las zonas de la curva que empujan la predicción hacia "con planeta". Se interpola al
    largo de la curva original y se normaliza a [0, 1] por curva. layer=None busca la última ReLU, que es la capa
    -2 en la arquitectura base y la -3 en las que suavizan antes del pooling (antialias).
    """
    if layer is None:
        layer = max(i for i, m in enumerate(clf.net_.features) if isinstance(m, torch.nn.ReLU))
    net = clf.net_.eval()
    store = {}
    handle = net.features[layer].register_forward_hook(lambda m, i, o: store.update(act=o))
    x, tab = _inputs(clf, X)
    logits = net(x, tab)
    act = store["act"]
    grads = torch.autograd.grad(logits.sum(), act)[0]
    handle.remove()
    weights = grads.mean(dim=2, keepdim=True)                    # (n, canales, 1)
    cam = torch.relu((weights * act).sum(dim=1)).detach().numpy()  # (n, largo reducido)
    length = x.shape[2]
    pos = np.linspace(0, cam.shape[1] - 1, length)
    cam = np.stack([np.interp(pos, np.arange(cam.shape[1]), c) for c in cam])
    return cam / np.maximum(cam.max(axis=1, keepdims=True), 1e-12)


def smooth(M: np.ndarray, width: int = 25) -> np.ndarray:
    """Media móvil por fila (para mostrar la saliencia, que es ruidosa punto a punto)."""
    kernel = np.ones(width) / width
    return np.stack([np.convolve(m, kernel, mode="same") for m in np.atleast_2d(M)])


def bls_transit_mask(z: np.ndarray, cadence_min: float = CADENCE_MIN, periods=PERIODS, durations=DURATIONS) -> tuple:
    """Puntos de la curva que caen dentro de los tránsitos del mejor ajuste BLS.

    Devuelve (máscara booleana del largo de z, período en días, duración en días).
    """
    t = _time_axis(len(z), cadence_min)
    model = BoxLeastSquares(t, z)
    res = model.power(periods, durations, objective="snr")
    i = int(np.argmax(res.power))
    mask = model.transit_mask(t, res.period[i], res.duration[i], res.transit_time[i])
    return mask, res.period[i], res.duration[i]


def attention_on_transits(cam: np.ndarray, mask: np.ndarray) -> float:
    """Cuánto más se concentra la atención dentro de los tránsitos del BLS que si fuera uniforme.

    = (fracción de la masa de Grad-CAM dentro de la máscara) / (fracción de puntos dentro de la máscara).
    1 significa que la CNN no mira especialmente los tránsitos del BLS; valores altos, que los mira.
    """
    if mask.sum() == 0 or cam.sum() == 0:
        return np.nan
    return (cam[mask].sum() / cam.sum()) / mask.mean()
