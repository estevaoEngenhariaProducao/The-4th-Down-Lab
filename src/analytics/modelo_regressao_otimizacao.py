"""
Modelagem de Regressão para Otimização de Estratégias - NFL 4º Down

Este módulo implementa modelos de regressão para otimizar decisões estratégicas
no futebol americano, especificamente para situações de 4º down.

Objetivo:
- Prever a probabilidade de sucesso em tentativas de 4º down
- Otimizar decisões: ir para frente vs chutar vs punting
- Maximizar EPA (Expected Points Added)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from scipy import stats
import warnings

warnings.filterwarnings('ignore')


class ModeloRegressaoEstrategia:
    """
    Classe para modelagem de regressão e otimização de estratégias em 4º down.
    """
    
    def __init__(self, random_state=42):
        """
        Inicializa o modelo de regressão.
        
        Args:
            random_state (int): Seed para reprodutibilidade
        """
        self.random_state = random_state
        self.modelo = None
        self.scaler = None
        self.features_importantes = None
        self.metricas_avaliacacao = {}
        
    def preparar_dados(self, df, variavel_alvo, features_selecionadas=None):
        """
        Prepara dados para treinamento do modelo.
        
        Args:
            df (pd.DataFrame): Dataset com os dados
            variavel_alvo (str): Nome da coluna alvo (ex: 'success', 'epa')
            features_selecionadas (list): Features para usar (usa todas se None)
            
        Returns:
            tuple: (X, y) preparado para o modelo
        """
        # Remover NaN
        df_limpo = df.dropna(subset=[variavel_alvo])
        
        if features_selecionadas is None:
            # Selecionar apenas colunas numéricas
            features_selecionadas = df_limpo.select_dtypes(
                include=[np.number]
            ).columns.tolist()
            
            # Remover a variável alvo da lista de features
            if variavel_alvo in features_selecionadas:
                features_selecionadas.remove(variavel_alvo)
        
        X = df_limpo[features_selecionadas].fillna(0)
        y = df_limpo[variavel_alvo]
        
        print(f"\n📊 Dados Preparados:")
        print(f"   • Shape do dataset: {X.shape}")
        print(f"   • Features: {features_selecionadas[:5]}... ({len(features_selecionadas)} total)")
        print(f"   • Variável alvo: {variavel_alvo}")
        print(f"   • Estatísticas de y: μ={y.mean():.3f}, σ={y.std():.3f}")
        
        return X, y, features_selecionadas
    
    def dividir_dados(self, X, y, test_size=0.2):
        """
        Divide dados em treino e teste.
        
        Args:
            X: Features
            y: Target
            test_size (float): Proporção do teste
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )
        
        print(f"\n✂️ Divisão Treino/Teste:")
        print(f"   • Treino: {X_train.shape[0]} amostras")
        print(f"   • Teste: {X_test.shape[0]} amostras")
        
        return X_train, X_test, y_train, y_test
    
    def treinar_regressao_linear(self, X_train, y_train):
        """
        Treina modelo de Regressão Linear.
        
        Args:
            X_train: Features de treino
            y_train: Target de treino
        """
        self.modelo = Pipeline([
            ('scaler', StandardScaler()),
            ('regressao', LinearRegression())
        ])
        
        self.modelo.fit(X_train, y_train)
        print("\n✅ Regressão Linear treinada com sucesso!")
    
    def treinar_ridge(self, X_train, y_train, alpha=1.0):
        """
        Treina modelo Ridge (L2 regularization).
        
        Args:
            X_train: Features de treino
            y_train: Target de treino
            alpha (float): Parâmetro de regularização
        """
        self.modelo = Pipeline([
            ('scaler', StandardScaler()),
            ('ridge', Ridge(alpha=alpha, random_state=self.random_state))
        ])
        
        self.modelo.fit(X_train, y_train)
        print(f"\n✅ Ridge Regression (α={alpha}) treinada com sucesso!")
    
    def treinar_lasso(self, X_train, y_train, alpha=0.1):
        """
        Treina modelo Lasso (L1 regularization).
        
        Args:
            X_train: Features de treino
            y_train: Target de treino
            alpha (float): Parâmetro de regularização
        """
        self.modelo = Pipeline([
            ('scaler', StandardScaler()),
            ('lasso', Lasso(alpha=alpha, random_state=self.random_state, max_iter=10000))
        ])
        
        self.modelo.fit(X_train, y_train)
        print(f"\n✅ Lasso Regression (α={alpha}) treinada com sucesso!")
    
    def avaliar_modelo(self, X_test, y_test, X_train=None, y_train=None):
        """
        Avalia o modelo nos dados de teste (e treino se fornecidos).
        
        Args:
            X_test: Features de teste
            y_test: Target de teste
            X_train: Features de treino (opcional)
            y_train: Target de treino (opcional)
        """
        # Predições
        y_pred_test = self.modelo.predict(X_test)
        
        # Cálculo de métricas
        mse = mean_squared_error(y_test, y_pred_test)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred_test)
        r2 = r2_score(y_test, y_pred_test)
        
        self.metricas_avaliacacao = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2
        }
        
        print(f"\n📈 Métricas de Avaliação (Teste):")
        print(f"   • MSE:  {mse:.6f}")
        print(f"   • RMSE: {rmse:.6f}")
        print(f"   • MAE:  {mae:.6f}")
        print(f"   • R²:   {r2:.6f}")
        
        # Métricas de treino se fornecidas
        if X_train is not None and y_train is not None:
            y_pred_train = self.modelo.predict(X_train)
            r2_train = r2_score(y_train, y_pred_train)
            print(f"\n📊 R² de Treino: {r2_train:.6f}")
            print(f"   • Diferença (Treino - Teste): {r2_train - r2:.6f}")
            if r2_train - r2 > 0.1:
                print("   ⚠️ Possível overfitting detectado!")
        
        return self.metricas_avaliacacao
    
    def extrair_features_importantes(self, feature_names, top_n=10):
        """
        Extrai as features mais importantes do modelo.
        
        Args:
            feature_names (list): Nomes das features
            top_n (int): Número de top features a retornar
        """
        # Obter coeficientes do modelo
        if hasattr(self.modelo.named_steps.get('regressao') or 
                   self.modelo.named_steps.get('ridge') or 
                   self.modelo.named_steps.get('lasso'), 'coef_'):
            
            coef_layer = (self.modelo.named_steps.get('regressao') or 
                         self.modelo.named_steps.get('ridge') or 
                         self.modelo.named_steps.get('lasso'))
            
            coeficientes = coef_layer.coef_
            
            # Ordenar por importância (valor absoluto)
            importancia_idx = np.argsort(np.abs(coeficientes))[-top_n:][::-1]
            
            self.features_importantes = pd.DataFrame({
                'Feature': [feature_names[i] for i in importancia_idx],
                'Coeficiente': coeficientes[importancia_idx],
                'Importância Absoluta': np.abs(coeficientes[importancia_idx])
            })
            
            print(f"\n🎯 Top {top_n} Features Mais Importantes:")
            print(self.features_importantes.to_string(index=False))
        
        return self.features_importantes
    
    def plotar_resultados(self, X_test, y_test, titulo="Análise de Regressão"):
        """
        Cria visualizações dos resultados da regressão.
        
        Args:
            X_test: Features de teste
            y_test: Target de teste
            titulo (str): Título da visualização
        """
        y_pred = self.modelo.predict(X_test)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(titulo, fontsize=16, fontweight='bold')
        
        # 1. Valor Real vs Predito
        axes[0, 0].scatter(y_test, y_pred, alpha=0.6, edgecolors='k')
        axes[0, 0].plot([y_test.min(), y_test.max()], 
                        [y_test.min(), y_test.max()], 
                        'r--', lw=2, label='Perfeito')
        axes[0, 0].set_xlabel('Valores Reais')
        axes[0, 0].set_ylabel('Valores Preditos')
        axes[0, 0].set_title('Predições vs Realidade')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # 2. Resíduos
        residuos = y_test - y_pred
        axes[0, 1].scatter(y_pred, residuos, alpha=0.6, edgecolors='k')
        axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0, 1].set_xlabel('Valores Preditos')
        axes[0, 1].set_ylabel('Resíduos')
        axes[0, 1].set_title('Análise de Resíduos')
        axes[0, 1].grid(alpha=0.3)
        
        # 3. Distribuição dos Resíduos
        axes[1, 0].hist(residuos, bins=30, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[1, 0].set_xlabel('Resíduos')
        axes[1, 0].set_ylabel('Frequência')
        axes[1, 0].set_title('Distribuição dos Resíduos')
        axes[1, 0].grid(alpha=0.3, axis='y')
        
        # 4. Q-Q Plot
        stats.probplot(residuos, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot')
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def fazer_previsoes(self, X_novo, nomes_features=None):
        """
        Faz predições para novos dados.
        
        Args:
            X_novo: Novos dados para predição
            nomes_features (list): Nomes das features para contexto
            
        Returns:
            np.array: Predições
        """
        predicoes = self.modelo.predict(X_novo)
        print(f"\n🔮 Predições Realizadas:")
        print(f"   • Número de predições: {len(predicoes)}")
        print(f"   • Média das predições: {predicoes.mean():.4f}")
        print(f"   • Desvio padrão: {predicoes.std():.4f}")
        print(f"   • Min: {predicoes.min():.4f}, Max: {predicoes.max():.4f}")
        
        return predicoes


# ============================================================================
# EXEMPLO DE USO
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("MODELAGEM DE REGRESSÃO PARA OTIMIZAÇÃO DE ESTRATÉGIAS - NFL")
    print("="*70)
    
    # Dados de exemplo (você pode substituir pelos seus dados)
    np.random.seed(42)
    n_amostras = 500
    
    dados_exemplo = pd.DataFrame({
        'distance_to_goal': np.random.uniform(1, 100, n_amostras),
        'yards_to_go': np.random.uniform(1, 40, n_amostras),
        'tempo_restante': np.random.uniform(0, 3600, n_amostras),
        'placar_diferenca': np.random.uniform(-28, 28, n_amostras),
        'down': np.random.choice([1, 2, 3, 4], n_amostras),
        'away_score': np.random.uniform(0, 50, n_amostras),
        'home_score': np.random.uniform(0, 50, n_amostras),
    })
    
    # Criar variável alvo (EPA - Expected Points Added)
    dados_exemplo['epa'] = (
        0.5 * dados_exemplo['distance_to_goal'] -
        0.3 * dados_exemplo['yards_to_go'] +
        0.001 * dados_exemplo['tempo_restante'] +
        0.1 * dados_exemplo['placar_diferenca'] +
        np.random.normal(0, 2, n_amostras)
    )
    
    # Criar variável de sucesso (binária)
    dados_exemplo['success'] = (dados_exemplo['epa'] > dados_exemplo['epa'].median()).astype(int)
    
    # ========================================================================
    # TREINAR MODELO
    # ========================================================================
    
    modelo = ModeloRegressaoEstrategia()
    
    # Preparar dados
    X, y, features = modelo.preparar_dados(
        dados_exemplo,
        variavel_alvo='epa'
    )
    
    # Dividir dados
    X_train, X_test, y_train, y_test = modelo.dividir_dados(X, y)
    
    # Treinar modelo Linear
    modelo.treinar_regressao_linear(X_train, y_train)
    
    # Avaliar
    modelo.avaliar_modelo(X_test, y_test, X_train, y_train)
    
    # Features importantes
    modelo.extrair_features_importantes(features, top_n=5)
    
    # Plotar resultados
    fig = modelo.plotar_resultados(X_test, y_test)
    plt.show()
    
    # Fazer predição em novo dado
    novo_dado = X_test.iloc[:5]
    predicoes = modelo.fazer_previsoes(novo_dado)
