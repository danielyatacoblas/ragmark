# Rerankers

Un reranker reordena los candidatos que devolvió el buscador. Lee la consulta y cada fragmento juntos, y estima qué tan relevante es el fragmento.

## Cross-encoder frente a bi-encoder

Los embeddings usan un bi-encoder: codifican consulta y documento por separado. Un cross-encoder los procesa juntos, por eso es más preciso y también mucho más lento.

## Cuándo vale la pena

El reranker solo se aplica a unos pocos candidatos, por ejemplo 20 o 30. En bases chicas, la mejora suele ser pequeña frente a su costo y su latencia.

## Opciones

Hay rerankers locales de código abierto y servicios pagos que cobran por millón de tokens. Un benchmark honesto mide la ganancia en recall y el costo extra por consulta.
