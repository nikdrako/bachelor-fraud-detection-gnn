# Temporal GNN для виявлення фінансового шахрайства

## Мотивація

У базовій роботі граф розглядається як **статична структура**, а часова інформація (`step`, `timestep`) використовується лише як звичайна числова ознака. Проте фінансові транзакційні мережі мають виражену **темпоральну природу**:

- Шахрайство часто проявляється через **швидкі послідовності транзакцій** (burst patterns)
- Патерни шахрайства **еволюціонують у часі** (concept drift)
- Реальна система повинна навчатися на **минулих** даних і передбачати **майбутні** загрози

Цей модуль реалізує три сучасних temporal GNN підходи, що враховують часову динаміку.

## Архітектура

### 1. EvolveGCN-H (Pareja et al., 2020)

Вагові матриці GCN **еволюціонують** через GRU між часовими знімками:

```
Snapshot t-1 → GCN(W_{t-1}) → H_{t-1}
                                  ↓ GRU
Snapshot t   → GCN(W_t)     → H_t
                                  ↓ GRU  
Snapshot t+1 → GCN(W_{t+1}) → H_{t+1} → Classify
```

**Перевага:** Автоматична адаптація до зміни графової структури.

### 2. TGAT — Temporal Graph Attention (Xu et al., 2020)

GAT з **Time2Vec** кодуванням — навчуваний temporal encoding:

```
Time2Vec(t) → [sin(ω₁t+φ₁), sin(ω₂t+φ₂), ..., ωt+b]
                              ↓
Features + Time2Vec → Temporal GAT → GRU → Classify
```

**Перевага:** Механізм уваги враховує часову близькість транзакцій.

### 3. TGN — Temporal Graph Network (Rossi et al., 2020)

Кожен вузол має **вектор пам'яті**, що оновлюється через GRU:

```
Memory(node_i) = GRU(Memory(node_i), Message(interactions))
                              ↓
[Features || Memory] → GraphSAGE → Classify
```

**Перевага:** Модель «пам'ятає» попередню поведінку кожного рахунку.

## Ключові відмінності від статичного підходу

| Аспект | Статичний GNN | Temporal GNN |
|--------|---------------|-------------|
| **Train/Test split** | Випадковий (stratified) | Часовий (train → минуле, test → майбутнє) |
| **Граф** | Один статичний граф | Послідовність знімків по часових вікнах |
| **Час як фіча** | Скаляр `step` у feature vector | Time2Vec + циклічне кодування (sin/cos) |
| **Temporal FE** | Немає | Циклічні кодування (24h, 7d), нормалізований час |
| **Між знімками** | Ніякого зв'язку | GRU / Memory передає інформацію |
| **Elliptic split** | Random 70/15/15 | Standard: train 1-34, val 35-42, test 43-49 |

## Структура

```
temporal_gnn/
├── config.py                    # Конфігурація
├── run_temporal.py              # Головний скрипт запуску
├── trainer.py                   # Тренер з temporal logic
├── data/
│   ├── temporal_utils.py        # Утиліти: snapshots, temporal FE, split
│   ├── temporal_elliptic.py     # Loader для Elliptic (49 timesteps)
│   └── temporal_paysim.py       # Loader для PaySim (windowed snapshots)
├── models/
│   ├── evolve_gcn.py            # EvolveGCN-H, EvolveGCN-O
│   ├── tgat.py                  # TGAT з Time2Vec
│   └── tgn.py                   # TGN з Node Memory
├── results/                     # Результати (створюється автоматично)
└── requirements.txt
```

## Використання

```bash
# Активувати середовище
cd temporal_gnn

# Запустити всі моделі на всіх датасетах
python run_temporal.py

# Тільки одна модель
python run_temporal.py --model EvolveGCN_H
python run_temporal.py --model TGAT
python run_temporal.py --model TGN

# Тільки один датасет
python run_temporal.py --dataset elliptic
python run_temporal.py --dataset paysim

# Конкретна комбінація з кастомними епохами
python run_temporal.py --model TGAT --dataset elliptic --epochs 100
```

## Temporal Split (Elliptic Bitcoin)

Стандартний temporal split з літератури (Weber et al., 2019):

| Split | Timesteps | Опис |
|-------|-----------|------|
| Train | 1 – 34 | Навчальні дані (ранні транзакції) |
| Val | 35 – 42 | Валідація (середні) |
| Test | 43 – 49 | Тестування (найновіші транзакції) |

Це реалістичніший сценарій, ніж випадковий split: модель повинна передбачити шахрайство на **невідомих майбутніх** транзакціях.

## Temporal Split (PaySim)

PaySim має 743 часових кроків (годин ≈ 31 день). Вони групуються у вікна по 30 steps (~1.25 доби):

| Split | Вікна | Опис |
|-------|-------|------|
| Train | 1 – 17 (≈70%) | Перші ~21 день |
| Val | 18 – 21 (≈15%) | ~21-26 день |  
| Test | 22 – 25 (≈15%) | Останні ~5 днів |

## Темпоральна інженерія ознак

Додаткові ознаки, що кодують часову інформацію:

1. **Циклічне кодування (24h):** `sin(2π·step/24)`, `cos(2π·step/24)` — добовий цикл
2. **Циклічне кодування (7d):** `sin(2π·step/168)`, `cos(2π·step/168)` — тижневий цикл
3. **Нормалізований час:** `(step - min) / (max - min)` — позиція в часі
4. **Time2Vec (TGAT):** навчувані частоти та фази — модель сама знаходить оптимальне кодування

## Функції втрат

У проєкті використовуються дві функції втрат для навчання моделей бінарної класифікації (fraud / non-fraud):

### 1. CrossEntropyLoss (за замовчуванням)

Стандартна крос-ентропія для багатокласової класифікації (у нашому випадку — 2 класи):

$$\mathcal{L}_{CE} = -\frac{1}{N}\sum_{i=1}^{N} \sum_{c=0}^{1} y_{i,c} \log(\hat{p}_{i,c})$$

Для бінарного випадку спрощується до:

$$\mathcal{L}_{CE} = -\frac{1}{N}\sum_{i=1}^{N} \left[ y_i \log(\hat{p}_i) + (1-y_i) \log(1-\hat{p}_i) \right]$$

де $\hat{p}_i = \text{softmax}(z_i)_1$ — передбачена ймовірність класу fraud.

**Варіант зі зваженими класами (Weighted CE):**

$$\mathcal{L}_{WCE} = -\frac{1}{N}\sum_{i=1}^{N} w_{y_i} \log(\hat{p}_{i, y_i}), \quad w_c = \frac{N}{2 \cdot N_c}$$

де $N_c$ — кількість прикладів класу $c$. Це балансує вплив мажоритарного та міноритарного класів.

**Реалізація:** `torch.nn.CrossEntropyLoss(weight=weights)` — приймає логіти (до softmax), використовує `log_softmax` внутрішньо.

### 2. Focal Loss (Lin et al., 2017)

Розширення крос-ентропії, що зменшує вплив «легких» прикладів і фокусує навчання на «складних»:

$$\mathcal{L}_{FL} = -\frac{1}{N}\sum_{i=1}^{N} \alpha_t \cdot (1 - p_t)^{\gamma} \cdot \log(p_t)$$

де:
- $p_t = \hat{p}_i$ якщо $y_i = 1$, інакше $p_t = 1 - \hat{p}_i$ — ймовірність правильного класу
- $\gamma \geq 0$ — **focusing parameter** (зменшує втрати для добре класифікованих прикладів)
- $\alpha_t$ — **балансуючий коефіцієнт**: $\alpha$ якщо $y_i = 1$ (fraud), $1 - \alpha$ якщо $y_i = 0$

**Параметри за замовчуванням:** $\gamma = 2.0$, $\alpha = 0.75$

**Інтуїція:**
- Коли модель впевнена ($p_t \to 1$): множник $(1-p_t)^\gamma \to 0$ → мінімальний внесок у loss
- Коли модель помиляється ($p_t \to 0$): множник $(1-p_t)^\gamma \to 1$ → повний внесок у loss
- $\alpha = 0.75$ надає більшу вагу fraud-класу (міноритарному)

**Реалізація (trainer.py):**
```python
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        loss = alpha_t * (1 - pt) ** self.gamma * ce
        return loss.mean()
```

### Конфігурація

| Параметр | Значення | Опис |
|----------|----------|------|
| `USE_FOCAL_LOSS` | `False` | Якщо `True` — Focal Loss, інакше CrossEntropy |
| `FOCAL_LOSS_GAMMA` | `2.0` | Focusing parameter |
| `FOCAL_LOSS_ALPHA` | `0.75` | Вага fraud-класу |

### Вибір функції втрат за сценарієм

| Скрипт / Сценарій | Функція втрат | Параметри |
|--------------------|---------------|-----------|
| `run_temporal.py` (за замовч.) | CrossEntropyLoss | без ваг |
| `run_elliptic_improved.py` (Phase 1) | Focal Loss | γ=2.0, α=0.75 |
| `run_elliptic_improved.py` (Phase 2) | Focal Loss | γ=2.0, α=0.75 |
| `run_baseline_and_e2.py` (Static + FL) | Focal Loss | γ=2.0, α=0.75 |
| `run_baseline_and_e2.py` (Static + CE) | Weighted CrossEntropy | $w_c = N/(2N_c)$ |
| `ready_to_prod` (production) | CrossEntropyLoss | без ваг (за замовч.) |

## Аналіз помилок класифікації (FP / FN)

### Зведена таблиця помилок по всіх моделях

#### Production-моделі (статичний граф, random split)

| Модель / Датасет | TP | TN | FP | FN | FPR | FNR | Threshold |
|---|---|---|---|---|---|---|---|
| GraphSAGE / PaySim | 1 226 | 13 764 | **4** | **6** | 0.03% | 0.49% | ~0.42 |
| GraphSAGE / Elliptic1 | 6 286 | 604 | **78** | **17** | 11.44% | 0.27% | ~0.35 |
| HybridGNN / Elliptic2 | 252 | 196 | **81** | **24** | 29.24% | 8.70% | 0.26 |

#### Temporal GNN-моделі (temporal split, Elliptic1)

| Модель | TP | TN | FP | FN | FPR | FNR | Threshold |
|---|---|---|---|---|---|---|---|
| EvolveGCN-H | 26 | 6 126 | 392 | 143 | 6.01% | **84.62%** | 0.255 |
| TGAT | 138 | 2 520 | 3 998 | 31 | **61.34%** | 18.34% | 0.185 |
| TGN | 75 | 4 136 | 2 382 | 94 | 36.54% | 55.62% | 0.070 |
| GraphSAGE+KNN+FL (2-phase) | 5 | 6 464 | 54 | 164 | 0.83% | **97.04%** | 0.541 |
| GraphSAGE+KNN+WCE (2-phase) | 108 | 5 276 | 1 242 | 61 | 19.05% | 36.09% | 0.398 |

#### Temporal GNN-моделі (temporal split, PaySim)

| Модель | TP | TN | FP | FN | FPR | FNR | Threshold |
|---|---|---|---|---|---|---|---|
| EvolveGCN-H | 1 239 | 1 221 | 58 | 25 | 4.53% | 1.98% | 0.495 |
| TGAT | 1 050 | 1 193 | 86 | 214 | 6.72% | 16.93% | 0.380 |
| **TGN** | **1 264** | **1 278** | **1** | **0** | **0.08%** | **0.00%** | 0.425 |

### Типові випадки хибнопозитивних класифікацій (FP)

**PaySim (FP = 4):**
- Легітимні транзакції типу TRANSFER з **нульовим залишком після операції** (`newbalanceOrig ≈ 0`), де ознака `is_full_withdraw = 1` імітує типовий fraud-патерн
- Рідкісні, але законні повні виведення коштів
- Ключова ознака-провокатор: `orig_equals_amount` (SHAP = 17.31) — коли сума дорівнює балансу, модель схильна класифікувати як fraud

**Elliptic1 (FP = 78, FPR = 11.44%):**
- Легітимні транзакції в **"сірій зоні"** — вузли, чиї ознаки типові для illicit-класу (той самий timestep, схожий профіль потоку коштів)
- Знижений поріг (~0.35 замість 0.50) підвищує чутливість, але тягне частину "підозрілих, але легальних" транзакцій через поріг
- Асиметрія моделі: TPR = 99.73% (licit) vs TNR = 88.56% (illicit) — очікувана при дисбалансі 9:1

**Elliptic2 (FP = 61–81, FPR = 22–29%):**
- Легітимні підграфи з **підозрілою топологією** — великий розмір зв'язної компоненти, нетипова структура ребер
- Граф-рівнева класифікація при екстремальному дисбалансі є фундаментально складнішою задачею

**Temporal-моделі на Elliptic1 (FPR до 61%):**
- TGAT з низьким порогом (0.185) класифікує майже все як fraud → масивний FPR
- Причина: темпоральний split створює "bi-temporal gap" — патерни fraud на timesteps 43–49 відрізняються від навчальних (1–34)

### Типові випадки хибнонегативних класифікацій (FN)

**PaySim (FN = 6):**
- Шахрайські транзакції з **малими сумами**, де `balance_error ≈ 0` — зміна балансу точно відповідає переказаній сумі, що виглядає легітимно
- Транзакції до отримувачів (`nameDest`), які **не зустрічалися в навчанні** → KNN-граф не має релевантних сусідів → GNN-агрегація не додає корисного сигналу

**Elliptic1 (FN = 17, FNR = 0.27%):**
- **Слабко-зв'язані illicit-вузли**, чиї граф-сусіди переважно licit — GNN-агрегація "розмиває" illicit-сигнал навколишніми лicit-ознаками
- Ізольовані illicit-вузли без кластерного ефекту

**Elliptic2 (FN = 17–40):**
- Підозрілі підграфи з **атиповою структурою** — дуже малі зв'язні компоненти (1–2 вузли), де всі ознаки близькі до середніх licit-значень
- "Замасковані" підозрілі підграфи з недостатнім структурним сигналом

**Temporal-моделі на Elliptic1 (FNR до 97%):**
- Focal Loss + високий поріг (>0.54) → модель стає надто консервативною і пропускає майже весь fraud
- EvolveGCN-H (FNR = 84.62%): модель фактично передбачає "все licit" — не знаходить достатньо fraud-патернів у часовому розщепленні

### Вплив порогу на баланс FP/FN

| Модель / Датасет | F1 при τ=0.50 | Оптим. поріг τ* | F1 при τ* | Приріст |
|---|---|---|---|---|
| GraphSAGE / PaySim | ~0.988 | ~0.42 | 0.9955 | +0.75 pp |
| GraphSAGE / Elliptic1 | ~0.890 | ~0.35 | 0.9271 | +3.7 pp |
| XGBoost / Elliptic2 | ~0.823 | ~0.38 | 0.8625 | +3.9 pp |
| HybridGNN / Elliptic2 | ~0.776 | **0.26** | 0.8276 | **+5.2 pp** |

Найбільший ефект від оптимізації порогу — на HybridGNN / Elliptic2: більшість fraud-ймовірностей кластерізуються в діапазоні 0.30–0.45 через некаліброваність виходів нейромережі при дисбалансі. Зсув з 0.50 → 0.26 рятує ці випадки.

### Асиметрія вартості помилок

| Тип помилки | Вартість за випадок | Приклад |
|---|---|---|
| **FP** (хибнотривожна) | ~$25 | Блокування легітимної транзакції, незручність клієнта |
| **FN** (пропущене шахрайство) | ~$5 000 | Не виявлене шахрайство, фінансові збитки |

Кожен FN коштує приблизно **200× дорожче** за FP. Це обґрунтовує стратегію зниження порогу, яка жертвує деяким FPR заради мінімізації FNR.

### Ключовий висновок

1. **PaySim** — найлегша задача: production-модель (GraphSAGE) допускає лише 4 FP і 6 FN; temporal TGN досягає ідеальної класифікації (FP=1, FN=0)
2. **Elliptic1** — production GraphSAGE (random split) майже ідеальний (FNR=0.27%), але temporal-моделі з realistic split різко деградують (FNR до 97%), що підтверджує ефект **concept drift**
3. **Elliptic2** — найскладніша задача: навіть найкращі моделі мають FPR≈22%, що обумовлено граф-рівневим характером класифікації при обмежених структурних відмінностях

## Посилання

1. **EvolveGCN:** Pareja et al. "EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs" (AAAI 2020) — https://arxiv.org/abs/1902.10191
2. **TGAT:** Xu et al. "Inductive Representation Learning on Temporal Graphs" (ICLR 2020) — https://arxiv.org/abs/2002.07962
3. **TGN:** Rossi et al. "Temporal Graph Networks for Deep Learning on Dynamic Graphs" (ICML 2020 Workshop) — https://arxiv.org/abs/2006.10637
4. **Time2Vec:** Kazemi et al. "Time2Vec: Learning a General Purpose Representation of Time" — https://arxiv.org/abs/1907.05321
5. **Elliptic temporal split:** Weber et al. "Anti-Money Laundering in Bitcoin" (KDD 2019)
