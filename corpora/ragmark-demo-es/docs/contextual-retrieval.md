# Contextual retrieval

Un fragmento aislado pierde información. La frase "las ventas subieron un 3 %" no dice de qué empresa ni de qué año.

## La técnica

Contextual retrieval agrega a cada fragmento una o dos oraciones que lo sitúan dentro del documento completo. Un modelo de lenguaje barato escribe ese contexto antes de indexar.

El texto con contexto se usa tanto para los embeddings como para el índice BM25.

## Costo de indexado

Hay que llamar al modelo una vez por fragmento, siempre con el documento completo en el prompt. La caché de prompt hace que el documento se cobre a precio reducido desde la segunda llamada.

## Qué medir

Se compara el recall@5 con y sin contexto sobre las mismas preguntas, y se reporta el costo total de indexado.
