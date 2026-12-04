# Postgres con pgvector

pgvector es una extensión de Postgres que agrega el tipo vector y operadores de distancia. Permite guardar embeddings junto a los datos de la aplicación.

## Índices

pgvector ofrece índices aproximados HNSW e IVFFlat. HNSW suele dar mejor recall con buena velocidad, a cambio de más memoria y un tiempo de construcción mayor.

## Búsqueda léxica en Postgres

Postgres tiene búsqueda de texto con tsvector y la función ts_rank_cd. Esa función no es BM25: no satura la frecuencia de términos igual. Un benchmark debe decir qué variante léxica usó cada motor.

## Cuándo elegirlo

Conviene cuando la aplicación ya usa Postgres o cuando varios procesos escriben a la vez.
