# Métricas de recuperación

Para evaluar un buscador hace falta un conjunto de preguntas con sus documentos relevantes marcados a mano.

## Recall@k

Recall@k es la fracción de documentos relevantes que aparecen entre los k primeros resultados. Con un solo documento relevante, vale 1 si aparece y 0 si no.

## MRR

El Mean Reciprocal Rank promedia 1 dividido por la posición del primer resultado relevante. Si el primero relevante sale en la posición 2, esa pregunta aporta 0,5.

## nDCG

nDCG premia que los relevantes salgan arriba, con un descuento logarítmico por posición, y normaliza contra el orden ideal.

## Intervalos de confianza

Con pocas preguntas, las métricas varían mucho. Un intervalo de confianza por bootstrap muestra si la diferencia entre dos configuraciones es real.
