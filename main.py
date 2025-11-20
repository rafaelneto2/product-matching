from concurrent.futures import ThreadPoolExecutor

import Levenshtein
import jellyfish
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv('produto_rows.csv')

palavras_chave = [
    'arroz', 'feijao', 'oleo', 'acucar', 'sal', 'farinha', 'cafe', 'macarrao', 'leite',
    'pao', 'margarina', 'biscoito', 'atum', 'sardinha', 'sabonete', 'shampoo',
    'condicionador', 'creme dental', 'detergente', 'papel higienico', 'absorvente'
]

def categorizar_produto(nome):
    nome_lower = nome.lower()
    for palavra in palavras_chave:
        if palavra in nome_lower:
            return palavra
    return None

df['categoria'] = df['nome'].apply(categorizar_produto)
df = df.dropna(subset=['categoria'])

_sbert_model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

def bag_of_words_cosine(a, b):
    vectorizer = CountVectorizer().fit([a, b])
    vectors = vectorizer.transform([a, b])
    return cosine_similarity(vectors)[0, 1]

def tfidf_cosine(a, b):
    vectorizer = TfidfVectorizer().fit([a, b])
    vectors = vectorizer.transform([a, b])
    return cosine_similarity(vectors)[0, 1]

def levenshtein_sim(a, b):
    dist = Levenshtein.distance(a, b)
    max_len = max(len(a), len(b))
    return 1 - dist / max_len if max_len else 0

def jaro_winkler_sim(a, b):
    return jellyfish.jaro_winkler_similarity(a, b)

def jaccard_sim(a, b):
    a_set = set(a.split())
    b_set = set(b.split())
    inter = len(a_set.intersection(b_set))
    union = len(a_set.union(b_set))
    return inter / union if union else 0

def bert(a, b):
    embeddings = _sbert_model.encode([a, b], convert_to_tensor=False)
    cosine_scores = util.pytorch_cos_sim(embeddings[0], embeddings[1])
    return cosine_scores.item()

def processar_categoria(categoria_grupo):
    categoria, grupo = categoria_grupo
    print(f"🔍 Comparando produtos da categoria: {categoria} ({len(grupo)} itens)")

    combinacoes = grupo.merge(grupo, how='cross')
    combinacoes = combinacoes[combinacoes['id_x'] < combinacoes['id_y']]

    def calcular_similaridades(row):
        a, b = row['nome_x'], row['nome_y']
        return pd.Series({
            'bag_of_words': bag_of_words_cosine(a, b),
            'tfidf': tfidf_cosine(a, b),
            'levenshtein': levenshtein_sim(a, b),
            'jaro_winkler': jaro_winkler_sim(a, b),
            'jaccard': jaccard_sim(a, b),
            'bert': bert(a, b)
        })

    similaridades = combinacoes.apply(calcular_similaridades, axis=1)
    grupo_resultado = pd.concat([combinacoes, similaridades], axis=1)
    grupo_resultado['media_sim'] = grupo_resultado[
        ['bag_of_words', 'tfidf', 'levenshtein', 'jaro_winkler', 'jaccard', 'bert']
    ].mean(axis=1)
    grupo_resultado['categoria'] = categoria

    return grupo_resultado

with ThreadPoolExecutor(max_workers=8) as executor:
    resultados_finais = list(executor.map(processar_categoria, df.groupby('categoria')))

resultados = pd.concat(resultados_finais, ignore_index=True)
melhores = resultados[resultados['media_sim'] > 0.85].sort_values('media_sim', ascending=False)

print("\n🧾 TOP MATCHES:")
print(melhores[['categoria', 'nome_x', 'nome_y', 'media_sim']].head(30))

resultados.to_csv('produtos_similaridade.csv', index=False)
melhores.to_csv('produtos_melhores_matches.csv', index=False)