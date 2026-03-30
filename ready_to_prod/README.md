# Ready to Production — Fraud Detection with GNNs

Повний набір коду, моделей та результатів для відтворення тренування моделей
виявлення шахрайства на трьох датасетах.

## Структура

```
ready_to_prod/
├── best_results.csv            # Зведена таблиця найкращих результатів
├── requirements.txt            # Залежності Python
├── README.md
│
├── src/                        # Спільний код (data loaders, models, utils)
│   ├── config.py               # Гіперпараметри
│   ├── data/
│   │   ├── elliptic_loader.py  # Завантажувач Elliptic Bitcoin
│   │   └── paysim_loader.py    # Завантажувач PaySim
│   ├── models/
│   │   └── gnn_models.py       # GCN, GAT, GraphSAGE
│   └── utils/
│       ├── trainer.py          # Trainer + FocalLoss
│       └── evaluation.py       # Метрики, графіки, порівняння
│
├── elliptic/                   # Dataset 1 — Elliptic Bitcoin
│   ├── gcn/
│   │   ├── train_elliptic_gcn.py
│   │   └── model/best_elliptic_gcn.pth
│   ├── gat/
│   │   ├── train_elliptic_gat.py
│   │   └── model/best_elliptic_gat.pth
│   └── graphsage/
│       ├── train_elliptic_graphsage.py
│       └── model/best_elliptic_graphsage.pth
│
├── paysim/                     # Dataset 2 — PaySim
│   ├── gcn/
│   │   ├── train_paysim_gcn.py
│   │   └── model/best_paysim_gcn.pth
│   └── graphsage/
│       ├── train_paysim_graphsage.py
│       └── model/best_paysim_graphsage.pth
│
└── elliptic2/                  # Dataset 3 — Elliptic2 (Subgraph Classification)
    ├── train_elliptic2.py      # XGBoost, LightGBM, RF, CatBoost, MLP, HybridGNN + Ensembles
    └── models/
        ├── xgboost_best.pkl
        ├── lightgbm_best.pkl
        ├── rf_best.pkl
        ├── mlp_best.pth
        └── Hybrid_SAGE_best.pth
```

## Датасети

### 1. Elliptic Bitcoin (GNN node classification)
- **Джерело**: `dataset2/elliptic_bitcoin_dataset/`
- **Вузли**: ~203K транзакцій, 166 ознак (94 локальні + 72 агреговані)
- **Мітки**: `illicit` (4,545) / `licit` (42,019) / `unknown` (відкинуто)
- **Моделі**: GCN, GAT, GraphSAGE (3 шари, 256 hidden, JK, BatchNorm, Residual)

### 2. PaySim (GNN node classification)
- **Джерело**: `dataset1/paysim dataset.csv`
- **Вузли**: до 100K транзакцій (стратифіковане підвибірка), 19 ознак (7 базових + 12 інженерних)
- **Графова структура**: KNN (k=5) за ознаками
- **Моделі**: GCN, GraphSAGE

### 3. Elliptic2 (Subgraph classification)
- **Джерело**: `daatsets/` (background_nodes.csv, background_edges.csv, connected_components.csv, ...)
- **Підграфи**: ~11K (2,763 suspicious + ~8K licit)
- **Ознаки**: 447-dim rich subgraph features (node stats, structural, spectral, pairwise)
- **Моделі**: XGBoost, LightGBM, RandomForest, CatBoost, MLP, Hybrid SAGE-GNN
- **Ансамблі**: Average, Stacking, K-Fold Bagging, Level-2 Stacking

## Найкращі результати

| Dataset    | Model          | F1     | AUC    |
|------------|----------------|--------|--------|
| Elliptic   | GraphSAGE      | 0.9616 | 0.9832 |
| PaySim     | GraphSAGE      | 0.9976 | 0.9993 |
| Elliptic2  | Ensemble_Stack | 0.8675 | 0.9217 |

## Встановлення

```bash
pip install -r requirements.txt
```

Для PyTorch Geometric з CUDA:
```bash
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

## Тренування

### Elliptic (приклад — GraphSAGE)
```bash
cd elliptic/graphsage
python train_elliptic_graphsage.py
```

### PaySim (приклад — GraphSAGE)
```bash
cd paysim/graphsage
python train_paysim_graphsage.py
```

### Elliptic2 (всі моделі разом)
```bash
cd elliptic2
python train_elliptic2.py
```

Кожен скрипт автоматично:
1. Завантажує дані з відповідного датасету
2. Виконує передобробку (нормалізація, побудова графу, feature engineering)
3. Тренує модель з оптимальними гіперпараметрами
4. Оптимізує поріг на validation set
5. Зберігає найкращу модель в `model/` та результати в `results/`

## Гіперпараметри

### GNN (Elliptic, PaySim)
- Hidden: 256, Layers: 3, Dropout: 0.3
- JumpingKnowledge: concatenation
- BatchNorm + Residual connections
- Optimizer: Adam (lr=0.01), CosineAnnealing (T_max=500, eta_min=1e-5)
- Early stopping: patience=100, metric=weighted F1
- Loss: FocalLoss (alpha=0.75, gamma=2.0) / class-weighted CE
- GAT heads: 4

### Elliptic2 (ML)
- XGBoost: 3000 trees, depth=9, lr=0.02, colsample=0.6
- LightGBM: 3000 trees, depth=9, lr=0.02, num_leaves=127
- CatBoost: 2000 iter, depth=8, lr=0.05
- MLP: 4 layers (512→512→512→256→2), GELU, dropout=0.3
- Hybrid GNN: SAGE+residual, 2 layers, hidden=128 + subgraph features

## Примітки

- Дані Elliptic2 завантажуються chunk-based для ефективного використання пам'яті
- PaySim обмежений до 100K семплів для швидкого тренування
- Всі моделі використовують class balancing (scale_pos_weight / SMOTE / oversampling)
- Threshold оптимізується на validation set (sweep 0.01–0.99)
