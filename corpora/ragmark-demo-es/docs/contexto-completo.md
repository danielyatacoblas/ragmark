# Contexto completo frente a RAG

Si todo el corpus cabe en la ventana de contexto del modelo, se puede saltar la recuperación y enviar todos los documentos en el prompt.

## Ventajas

El modelo ve toda la información: no hay fragmentos perdidos por un mal ranking. Para un corpus de unas pocas decenas de páginas puede rendir igual o mejor que RAG.

## Desventajas

Cada pregunta paga todos los tokens del corpus. Con caché de prompt el costo baja, pero la latencia crece con el tamaño del contexto.

## Un umbral práctico

Una regla razonable es usar contexto completo solo si el corpus no pasa de unos 90 000 tokens, y medir el resultado contra el híbrido.
