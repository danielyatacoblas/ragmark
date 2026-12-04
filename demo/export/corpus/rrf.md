# Reciprocal Rank Fusion

Reciprocal Rank Fusion, o RRF, combina varias listas de resultados en una sola. Es la forma más simple de construir una búsqueda híbrida.

## La fórmula

Cada documento recibe la suma de 1 / (k + posición) en cada lista donde aparece. La posición empieza en 1. La constante k suele valer 60.

Un documento que sale tercero en BM25 y primero en la búsqueda vectorial suma 1/63 + 1/61.

## Por qué es robusta

RRF solo usa posiciones, no puntajes. No hace falta calibrar la escala de BM25 contra la escala del coseno, que son muy distintas.

## Uso típico

Se recuperan unos 20 candidatos con cada método, se fusionan con RRF y se toman los primeros cinco. Si hay un reranker, se aplica después de la fusión.
