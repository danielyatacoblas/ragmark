# Estrategias de chunking

Chunking es partir cada documento en fragmentos antes de indexarlo. El buscador devuelve fragmentos, no documentos enteros.

## Ventana fija

La estrategia más simple corta cada cierto número de caracteres o tokens, con un solapamiento entre fragmentos vecinos para no partir una idea en dos.

## Recursiva

La partición recursiva intenta cortar primero por párrafos, luego por líneas, luego por oraciones y al final por palabras. Respeta mejor la estructura del texto.

## Por encabezados

En documentos con secciones, conviene un fragmento por sección. El título de la sección se repite al inicio de cada fragmento para no perder el contexto.

## Tamaño

Fragmentos muy pequeños pierden contexto. Fragmentos muy grandes diluyen la información relevante y gastan más tokens en la respuesta.
