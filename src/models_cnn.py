"""CNN 1D para clasificar curvas de luz, con interfaz tipo scikit-learn (fit / predict_proba)."""
import math

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn

CLIP_MIN, CLIP_MAX = -30.0, 5.0  # recorte de la entrada: evita que estrellas patológicas desestabilicen el entrenamiento


class BlurPool1d(nn.Module):
    """Submuestreo con suavizado previo (anti-aliasing; Zhang, 2019, "Making convolutional networks shift-invariant again").

    Un MaxPool con paso s solo mira las posiciones múltiplos de s: si la curva se corre 1 punto, la red ve otros
    valores y su salida puede cambiar mucho (la salida depende de la "fase" de la grilla). Aquí se suaviza cada
    canal con un filtro binomial de 2s-1 coeficientes antes de tomar una posición cada s, de modo que correr la
    entrada cambia la salida de forma gradual. El filtro es fijo (no se entrena).
    """

    def __init__(self, channels: int, stride: int):
        super().__init__()
        k = 2 * stride - 1
        coef = torch.tensor([float(math.comb(k - 1, i)) for i in range(k)])
        self.register_buffer("filt", (coef / coef.sum()).view(1, 1, k).repeat(channels, 1, 1))
        self.stride, self.pad, self.channels = stride, k // 2, channels

    def forward(self, x):
        x = nn.functional.pad(x, (self.pad, self.pad), mode="reflect")
        return nn.functional.conv1d(x, self.filt, stride=self.stride, groups=self.channels)


class CNN1D(nn.Module):
    """Bloques Conv1D -> BatchNorm -> ReLU -> MaxPool, pooling global y capa densa.

    Por defecto: tres bloques y global max pooling. El max pooling pregunta "¿algún filtro encontró su patrón
    en CUALQUIER parte de la curva?", de modo que no importa en qué instante ocurra la caída del tránsito.
    global_pool="maxavg" concatena además el promedio global: el máximo dice si apareció una caída, y el
    promedio, cuántas veces o qué tan extendida está la activación (una pista de la repetición del tránsito,
    que el máximo solo no ve).

    n_tab > 0 la vuelve híbrida: una rama densa recibe n_tab features tabulares (las del BLS) y su salida se
    concatena con la de la rama convolucional antes de la capa final.
    antialias=True reemplaza cada MaxPool(pool) por MaxPool(pool, paso 1) + BlurPool1d(pool): la red deja de
    depender de la alineación entre la curva y la grilla del pooling (ver BlurPool1d).
    La salida es un logit (la sigmoide se aplica al predecir).
    """

    def __init__(self, channels=(16, 32, 64), kernel_sizes=(7, 5, 5), pool=4, dropout=0.3, global_pool="max",
                 n_tab=0, tab_hidden=32, antialias=False):
        super().__init__()
        layers, in_ch = [], 1
        for ch, k in zip(channels, kernel_sizes):
            layers += [nn.Conv1d(in_ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch), nn.ReLU()]
            layers += [nn.MaxPool1d(pool, stride=1), BlurPool1d(ch, pool)] if antialias else [nn.MaxPool1d(pool)]
            in_ch = ch
        self.features = nn.Sequential(*layers)
        self.global_pool = global_pool
        n_out = in_ch * (2 if global_pool == "maxavg" else 1)
        self.tab = None
        if n_tab > 0:
            self.tab = nn.Sequential(nn.Linear(n_tab, tab_hidden), nn.ReLU())
            n_out += tab_hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_out, 1))

    def forward(self, x, tab=None):             # x: (batch, 1, n_puntos); tab: (batch, n_tab) si es híbrida
        h = self.features(x)                    # (batch, canales, n_puntos reducido)
        g = h.max(dim=2).values                 # global max pooling
        if self.global_pool == "maxavg":
            g = torch.cat([g, h.mean(dim=2)], dim=1)
        if self.tab is not None:
            g = torch.cat([g, self.tab(tab)], dim=1)
        return self.head(g).squeeze(1)          # logit por estrella


# Variantes de arquitectura para el estudio de ablación (cada una cambia UNA cosa respecto de "base").
ARCHS = {
    "base":     {},
    "profunda": {"channels": (16, 32, 64, 128), "kernel_sizes": (7, 5, 5, 5)},  # 4 bloques: campo receptivo ~4 veces mayor
    "ancha":    {"kernel_sizes": (15, 11, 7)},                                  # filtros más largos que un tránsito típico
    "maxavg":   {"global_pool": "maxavg"},                                      # máximo y promedio globales
    "pool2":    {"pool": 2},                                                    # menos reducción: curvas cortas (limpio)
    "blur":     {"antialias": True},                                            # pooling con suavizado previo
    "pool2_blur": {"pool": 2, "antialias": True},
}


def signed_log(X: np.ndarray) -> np.ndarray:
    """sign(x)·log(1 + |x|): comprime las colas largas de features como bls_snr (de ~10 a ~400) sin perder el signo.

    No se usa una transformación por cuantiles porque aplasta los valores extremos, que es donde está la señal
    con eventos raros (le pasó a la regresión logística, ver notebook 09).
    """
    return np.sign(X) * np.log1p(np.abs(X))


def _to_tensor(X: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.clip(X, CLIP_MIN, CLIP_MAX), dtype=torch.float32).unsqueeze(1)


def augment_batch(xb: torch.Tensor, gen: torch.Generator, noise_std: float = 0.1, shift: bool = True,
                  flip: bool = True) -> torch.Tensor:
    """Data augmentation para series de tiempo, aplicada a cada curva del lote por separado.

    - Desplazamiento circular aleatorio: el tránsito puede ocurrir en cualquier instante.
    - Inversión temporal con probabilidad 0,5: un tránsito es (aprox.) simétrico, así que la
      curva invertida sigue siendo una estrella con planeta.
    - Ruido gaussiano de desviación noise_std (en unidades de la desviación robusta, ya normalizada).
    """
    n, _, length = xb.shape
    if shift:
        shifts = torch.randint(0, length, (n,), generator=gen)
        idx = (torch.arange(length).unsqueeze(0) + shifts.unsqueeze(1)) % length   # (n, length)
        xb = torch.gather(xb, 2, idx.unsqueeze(1))
    if flip:
        flip_mask = torch.rand(n, generator=gen) < 0.5
        xb = torch.where(flip_mask[:, None, None], xb.flip(2), xb)
    if noise_std > 0:
        xb = xb + noise_std * torch.randn(xb.shape, generator=gen)
    return xb


def class_pos_weight(y: np.ndarray, mode: str = "balanced") -> float:
    """Peso de la clase positiva en la pérdida.

    'balanced': negativos / positivos (~136); 'sqrt': su raíz (~12), un término medio que penaliza
    menos las falsas alarmas; 'none': sin ponderación (1).
    """
    ratio = np.sum(y == 0) / max(np.sum(y == 1), 1)
    return {"balanced": ratio, "sqrt": np.sqrt(ratio), "none": 1.0}[mode]


class CNNClassifier(BaseEstimator, ClassifierMixin):
    """Entrena la CNN 1D con pérdida ponderada por clase (pos_weight según class_weight).

    Número de épocas fijo (sin early stopping): con ~7 positivos por fold, un conjunto de validación
    interno sería demasiado ruidoso, y usar el fold de evaluación para parar sería una fuga de información.

    Opciones (todas apagadas por defecto, equivalen a la versión inicial del informe de avance):
        augment: aplica augment_batch a cada lote de entrenamiento.
        aug_shift, aug_flip: con augment=True, activan el desplazamiento circular y la inversión temporal (ambos
            encendidos por defecto); noise_std=0 apaga el ruido. Sirven para medir cada transformación por separado.
        class_weight: 'balanced', 'sqrt' o 'none' (ver class_pos_weight).
        cosine_lr: tasa de aprendizaje decreciente (coseno) a lo largo de las épocas.
        arch: nombre de una variante de ARCHS ('base', 'profunda', 'ancha', 'maxavg').
        n_tab: CNN híbrida. Las ÚLTIMAS n_tab columnas de X son features tabulares (por ejemplo, las del BLS) y
            el resto es la curva. Las features pasan por signed_log y se estandarizan con la media y la desviación
            del conjunto de entrenamiento de cada fold (dentro de fit, para que no haya fuga entre folds).
            La augmentation solo se aplica a la curva: las features describen la estrella completa y no cambian
            al desplazarla o invertirla.
        tta_shifts: si es > 1, la probabilidad predicha es el promedio sobre la curva desplazada circularmente
            0, 1, ..., tta_shifts - 1 puntos (test-time augmentation). Con tta_shifts igual al paso total del
            pooling (pool ** n_bloques), la predicción ya no depende de la alineación con la grilla.
    """

    def __init__(self, epochs=20, batch_size=64, lr=1e-3, weight_decay=1e-4, dropout=0.3, augment=False,
                 noise_std=0.1, aug_shift=True, aug_flip=True, class_weight="balanced", cosine_lr=False, arch="base",
                 n_tab=0, tta_shifts=0, seed=0, verbose=False):
        self.tta_shifts = tta_shifts
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.augment = augment
        self.noise_std = noise_std
        self.aug_shift = aug_shift
        self.aug_flip = aug_flip
        self.class_weight = class_weight
        self.cosine_lr = cosine_lr
        self.arch = arch
        self.n_tab = n_tab
        self.seed = seed
        self.verbose = verbose

    def _split(self, X):
        """Separa X en (curva como tensor, features tabulares estandarizadas como tensor o None)."""
        if not self.n_tab:
            return _to_tensor(X), None
        T = signed_log(X[:, -self.n_tab:])
        T = (T - self.tab_mean_) / self.tab_std_
        return _to_tensor(X[:, :-self.n_tab]), torch.tensor(T, dtype=torch.float32)

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        if self.n_tab:
            T = signed_log(X[:, -self.n_tab:])
            self.tab_mean_ = T.mean(axis=0)
            self.tab_std_ = np.where(T.std(axis=0) > 0, T.std(axis=0), 1.0)
        Xt, Tt = self._split(X)
        yt = torch.tensor(y, dtype=torch.float32)
        self.net_ = CNN1D(dropout=self.dropout, n_tab=self.n_tab, **ARCHS[self.arch])
        pos_weight = torch.tensor(float(class_pos_weight(y, self.class_weight)))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs) if self.cosine_lr else None
        n = len(Xt)
        for epoch in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(n, generator=gen)
            total = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                xb = augment_batch(Xt[idx], gen, self.noise_std, self.aug_shift, self.aug_flip) if self.augment else Xt[idx]
                tb = Tt[idx] if Tt is not None else None
                opt.zero_grad()
                loss = loss_fn(self.net_(xb, tb), yt[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            if sched is not None:
                sched.step()
            if self.verbose:
                print(f"época {epoch + 1}/{self.epochs}  pérdida {total / n:.4f}")
        self.classes_ = np.array([0, 1])
        return self

    def _predict(self, Xt, Tt):
        with torch.no_grad():
            return torch.cat([
                torch.sigmoid(self.net_(Xt[i:i + 256], Tt[i:i + 256] if Tt is not None else None))
                for i in range(0, len(Xt), 256)
            ]).numpy()

    def predict_proba(self, X):
        self.net_.eval()
        Xt, Tt = self._split(X)
        shifts = range(max(self.tta_shifts, 1))
        p = np.mean([self._predict(torch.roll(Xt, k, dims=2), Tt) for k in shifts], axis=0)
        return np.c_[1 - p, p]
