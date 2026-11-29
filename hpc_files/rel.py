import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mlxtend.evaluate import bias_variance_decomp
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split

# --- CONFIGURACAO ---
SEMENTE = 42
TAMANHO_TESTE = 0.3
N_CPUS = 1  # Alinhado com o cpus-per-task do SLURM

# Importa DF e amostra
df = pd.read_pickle("data/indice_refracao.pkl")
y = df["Indice de Refracao"].to_numpy()
X = df.drop(columns=["Indice de Refracao"]).to_numpy()

# DIVISAO TREINO-TESTE
tamanhos_de_amostra = np.unique(np.logspace(2, 4.5, num=100).astype("int"))
lambdas = np.logspace(-4, 4, num=100)

X_treino_total, X_teste, y_treino_total, y_teste = train_test_split(
    X, y, test_size=TAMANHO_TESTE, random_state=SEMENTE
)

def processar_tamanho(tamanho_amostra):
    X_treino = X_treino_total[:tamanho_amostra]
    y_treino = y_treino_total[:tamanho_amostra]

    # DEFININDO MODELOS PARA BIAS_VARIANCE_DECOMP
    modelos_bench = [
        RidgeCV(alphas=lambdas, cv=5),
        LassoCV(alphas=lambdas, cv=5, max_iter=5_000),
        LinearRegression(),
        DummyRegressor(),
    ]

    resultado_tamanho = {}

    for modelo in modelos_bench:
        nome_classe = modelo.__class__.__name__

        mse, vies, variancia = bias_variance_decomp(
            modelo,
            X_treino, y_treino,
            X_teste, y_teste,
            loss='mse',
            num_rounds=100,
            random_seed=SEMENTE
        )

        resultado_tamanho[nome_classe] = {
            "mse": mse,
            "vies": vies,
            "variancia": variancia
        }

    return resultado_tamanho

# --- EXECUCAO PARALELA ---
resultados = Parallel(n_jobs=N_CPUS, verbose=5)(
    delayed(processar_tamanho)(tamanho)
    for tamanho in tamanhos_de_amostra
)

# --- CONSOLIDAÇÃO E SALVAMENTO ---
modelos = ["RidgeCV", "LassoCV", "LinearRegression", "DummyRegressor"]
chaves = ["mse", "vies", "variancia"]

for modelo in modelos:
    dados_modelo = {chave: [res[modelo][chave] for res in resultados] for chave in chaves}
    df_res = pd.DataFrame(dados_modelo, index=tamanhos_de_amostra)
    df_res.to_csv(f"data/apd_{modelo.lower()}.csv")