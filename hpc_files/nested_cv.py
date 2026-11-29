import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, RidgeCV, LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.base import clone


# Importa dados
df = pd.read_pickle("indice_refracao.pkl")
df.index = range(len(df))

y = df.pop("Indice de Refracao")
X = df

###############################################################################
#                 Divisão treino-teste por Holdout                            #
###############################################################################

TAMANHO_TESTE = 0.1
SEMENTE = 42 

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=TAMANHO_TESTE, random_state=SEMENTE
)

NUM_EXEMPLOS = 12_000

y_treino.index = range(len(y_treino))
X_treino.index = range(len(X_treino))

y_treino = y_treino.iloc[:NUM_EXEMPLOS]
X_treino = X_treino.iloc[:NUM_EXEMPLOS]

###############################################################################
#                                Função de suporte                            #
###############################################################################

def realizar_validacao_cruzada(modelo, X, y, K=5, random_state=SEMENTE):
    """
    Realiza a validação cruzada K-Fold para um modelo genérico, utilizando o
    desvio padrão (y.std()) na normalização do RMSE (NRMSE_std).
    """
    nome_modelo = modelo.__class__.__name__
    print(f"\n--- Avaliando modelo: {nome_modelo} ---\nNúmero de exemplos: {NUM_EXEMPLOS}")

    kf = KFold(n_splits=K, shuffle=True, random_state=random_state)
    y_std = y.std(ddof=1)

    rmse_scores = []
    nrmse_scores = []
    r2_scores = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        modelo_fold = clone(modelo)

        modelo_fold.fit(X_tr, y_tr)

        y_pred = modelo_fold.predict(X_val)

        rmse = root_mean_squared_error(y_val, y_pred)
        nrmse_std = (rmse / y_std) * 100  
        r2 = r2_score(y_val, y_pred)

        rmse_scores.append(rmse)
        nrmse_scores.append(nrmse_std)
        r2_scores.append(r2)

        print(f"Fold {fold} - RMSE: {rmse:.5f} | NRMSE_std: {nrmse_std:.2f}% | R²: {r2:.4f}")

    rmse_media, rmse_std = np.mean(rmse_scores), np.std(rmse_scores)
    nrmse_media, nrmse_std = np.mean(nrmse_scores), np.std(nrmse_scores)
    r2_media, r2_std = np.mean(r2_scores), np.std(r2_scores)

    print("-" * 55)
    print(f"Resultados Finais da Validação Cruzada ({K} Folds):")
    print(f"RMSE  médio:     {rmse_media:.5f} ± {rmse_std:.5f}")
    print(f"NRMSE_std médio: {nrmse_media:.2f}% ± {nrmse_std:.2f}%")
    print(f"R²    médio:     {r2_media:.4f} ± {r2_std:.4f}")
    print("-" * 55)

    return {
        "rmse_media": rmse_media, "rmse_std": rmse_std,
        "nrmse_media": nrmse_media, "nrmse_std": nrmse_std,
        "r2_media": r2_media, "r2_std": r2_std,
    }

###############################################################################
#                            Avaliação dos modelos                            #
###############################################################################

alphas_ridge = np.logspace(0, 4, num=500)
alphas_lasso = np.logspace(-5, 0, num=500)
resultados_finais = {}

# 1. Baseline
baseline = DummyRegressor(strategy="mean")
resultados_finais['Baseline'] = realizar_validacao_cruzada(baseline, X_treino, y_treino)

# 2. Regressão Linear Simples
lr = LinearRegression()
resultados_finais['Regressao_Linear'] = realizar_validacao_cruzada(lr, X_treino, y_treino)

# 3. Ridge 
ridge_cv = RidgeCV(alphas=alphas_ridge)
resultados_finais['Ridge'] = realizar_validacao_cruzada(ridge_cv, X_treino, y_treino)

# 4. LASSO 
lasso_cv = LassoCV(alphas=alphas_lasso, max_iter=10_000, n_jobs=-1)
resultados_finais['Lasso'] = realizar_validacao_cruzada(lasso_cv, X_treino, y_treino)

###############################################################################
#                      Salvando resultados em .CSV                            #
###############################################################################

df_resultados = pd.DataFrame(resultados_finais).T
df_resultados.index.name = 'Modelo'

# Salva no formato .csv
df_resultados.to_csv('metricas_validacao_cruzada.csv')

print("\nScript finalizado com sucesso! Resultados salvos em 'metricas_validacao_cruzada.csv'.")