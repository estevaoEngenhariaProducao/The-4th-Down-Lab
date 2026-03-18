import nfl_data_py as nfl
import pandas as pd
import os

def test_ingestion():
    print("Testando conexao com nfl_data_py...")
    try:
        # Tenta carregar dados básicos de rosters da última temporada (2023)
        rosters = nfl.import_seasonal_rosters([2023])
        print(f"Sucesso! Carregados {len(rosters)} jogadores.")
        print("\nExemplo de dados:")
        print(rosters[['player_name', 'team', 'position']].head())
        
        # Cria diretório de dados se não existir
        if not os.path.exists('data'):
            os.makedirs('data')
            
        return True
    except Exception as e:
        print(f"Erro na ingestao: {e}")
        return False

if __name__ == "__main__":
    test_ingestion()
