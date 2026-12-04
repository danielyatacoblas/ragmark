# Caché de prompt

Muchos proveedores de modelos permiten guardar en caché el inicio de un prompt que se repite. Las llamadas siguientes leen ese bloque de la caché y lo cobran mucho más barato.

## Cuándo se aprovecha

Sirve cuando un bloque largo se repite casi igual: un documento completo, instrucciones extensas o ejemplos fijos. El bloque cacheado debe ir al principio del prompt.

## Duración

La caché dura unos minutos desde el último uso. Escribir en la caché cuesta algo más que una entrada normal; leer de ella cuesta una fracción.

## En RAG

En contextual retrieval, el documento completo se repite en cada llamada, una por fragmento. Es el caso ideal para la caché.
