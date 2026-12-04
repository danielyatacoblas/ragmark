# SQLite como motor de búsqueda

SQLite guarda toda la base en un solo archivo y no necesita servidor. Para bases chicas es suficiente también como motor de búsqueda.

## FTS5

FTS5 es la extensión de búsqueda de texto completo de SQLite. Trae una función bm25() nativa para ordenar resultados. Su tokenizador unicode61 puede ignorar tildes.

## Vectores con sqlite-vec

La extensión sqlite-vec agrega tablas virtuales para vectores y búsqueda de vecinos más cercanos con distancia coseno. Es software joven, anterior a la versión 1, así que conviene fijar la versión.

## Un solo archivo

Con FTS5 y sqlite-vec, el texto, el índice léxico y los vectores viven en el mismo archivo. Copiar el índice es copiar un archivo.
