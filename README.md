# 💬 PLN: Análise de Feedbacks de Clientes

Trabalho acadêmico de Processamento de Linguagem Natural (PLN) em português. O script processa uma lista de feedbacks de clientes sobre produtos, positivos e negativos, e passa por três etapas: pré-processamento, representação vetorial das palavras e análise de sentimento.

## ⚙️ Etapas

| Etapa | O que faz | Ferramenta |
|---|---|---|
| 1. Pré-processamento | Tokenização, remoção de pontuação, lematização e stemming | spaCy (`pt_core_news_sm`) e NLTK (Snowball) |
| 2. Representação vetorial | Treina um modelo Word2Vec com os feedbacks, calcula similaridade entre palavras e busca termos mais próximos | Gensim |
| 3. Análise de sentimento | Classifica cada feedback com um modelo BERT em português (BERTimbau) | Hugging Face Transformers |

## 📁 Arquivos

| Arquivo | Conteúdo |
|---|---|
| `pln_feedbacks.py` | Código completo das três etapas |
| `PLN TEXT.docx` | Relatório do trabalho |
| `Tabela explicativa.docx` | Tabela de apoio com os conceitos usados |

## ▶️ Como rodar

```bash
pip install nltk spacy gensim transformers torch
python -m spacy download pt_core_news_sm
python pln_feedbacks.py
```

## 💡 Próximos passos

- Usar um modelo BERT já ajustado para sentimento em português, para que os rótulos venham como positivo e negativo
- Comparar o resultado com um classificador simples (TF-IDF + Naive Bayes)

## 🛠️ Tecnologias

Python · spaCy · NLTK · Gensim (Word2Vec) · Transformers (BERT)

## 👤 Autor

**Winicius César** · [LinkedIn](https://www.linkedin.com/in/winicius-cesar) · [Portfólio](https://portfoliowinicius.vercel.app)
