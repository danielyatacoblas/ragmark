# Evaluación de respuestas

Medir la recuperación no basta. También importa si la respuesta generada es fiel al contexto y si responde la pregunta.

## Faithfulness

Faithfulness mide qué parte de las afirmaciones de la respuesta está respaldada por los fragmentos recuperados. Una respuesta con datos inventados tiene faithfulness baja, aunque suene correcta.

## Relevancia y corrección

La relevancia mide si la respuesta atiende la pregunta. La corrección la compara con una respuesta de oro escrita por una persona.

## Juez LLM

Estas métricas suelen calcularlas un modelo de lenguaje que actúa como juez. El juez también se equivoca, así que se valida contra etiquetas humanas con el kappa de Cohen. Un kappa menor que 0,6 indica que el juez no es confiable.
