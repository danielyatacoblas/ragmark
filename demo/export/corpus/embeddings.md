# Embeddings y búsqueda vectorial

Un embedding es un vector de números que representa el significado de un texto. Un modelo de embeddings convierte frases parecidas en vectores cercanos.

## Similitud coseno

La cercanía se mide casi siempre con la similitud coseno: el coseno del ángulo entre dos vectores. Vale 1 cuando apuntan en la misma dirección y 0 cuando no tienen relación.

Si los vectores están normalizados a longitud 1, el coseno es igual al producto punto, que es más barato de calcular.

## Ventajas y límites

La búsqueda vectorial encuentra paráfrasis y sinónimos que la búsqueda léxica no ve. A cambio, confunde a veces términos exactos, como dos códigos de producto que solo difieren en un dígito.

## Modelos locales

Un modelo multilingüe local, como bge-m3, genera embeddings sin enviar texto a un tercero. Es la opción recomendada para datos privados.
