---
title: Guía de RAG híbrido
---

# Guía de RAG híbrido

La recuperación aumentada con generación (RAG) combina un buscador con un modelo de lenguaje.
El modelo responde usando solo los fragmentos recuperados y cita sus fuentes.

## Búsqueda léxica con BM25

BM25 puntúa documentos por la frecuencia de los términos de la consulta, corregida por la
longitud del documento. Funciona muy bien con nombres propios, códigos y siglas exactas.

## Búsqueda vectorial

Los embeddings convierten texto en vectores. Dos textos con significado parecido quedan cerca,
aunque no compartan palabras. Sirve para sinónimos y paráfrasis.

## Fusión con RRF

Reciprocal Rank Fusion suma 1 / (k + posición) de cada lista de resultados.
No necesita calibrar puntajes entre BM25 y la búsqueda vectorial, por eso es robusta.

- Valor típico de k: 60.
- Se aplica después de recuperar el top 20 de cada método.
