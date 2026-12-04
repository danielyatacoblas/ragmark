# Costo por consulta

El costo de un sistema RAG se mide en dólares por cada mil consultas. Así se comparan configuraciones y proveedores.

## Qué entra en la cuenta

Entran los tokens de entrada y salida del modelo que responde, los embeddings de la consulta, el reranker si existe y la infraestructura del almacén de vectores.

## Indexado

El indexado se paga una vez: embeddings de todos los fragmentos y, si se usa, el contexto generado para cada fragmento.

## Servicios gestionados

Un servicio gestionado de RAG no siempre cobra una tarifa propia, pero sí cobra los recursos que usa por debajo, como la base de datos que queda encendida aunque no haya consultas.
